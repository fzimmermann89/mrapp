import server from "@typefox/pyright-browser/dist/pyright.worker.js?raw";
import * as monaco from "monaco-editor/esm/vs/editor/editor.api.js";
import { BrowserMessageReader, BrowserMessageWriter, createMessageConnection } from "vscode-jsonrpc/browser";
import type { CompletionList, CompletionItem, Diagnostic, Hover } from "vscode-languageserver-types";

let libraries: Promise<unknown> | undefined;
function loadLibraries() {
  return (libraries ??= fetch("./libraries.json")
    .then((response) => response.json())
    .catch((error) => {
      libraries = undefined;
      throw error;
    }));
}

const position = (p: monaco.Position) => ({ line: p.lineNumber - 1, character: p.column - 1 });

/** One local language server per open editor. All paths are in Pyright's in-memory workspace. */
export function connect(model: monaco.editor.ITextModel, status: (message: string) => void) {
  const workerUrl = URL.createObjectURL(new Blob([server], { type: "text/javascript" }));
  const worker = new Worker(workerUrl);
  worker.postMessage({ type: "browser/boot", mode: "foreground" });
  const rpc = createMessageConnection(new BrowserMessageReader(worker), new BrowserMessageWriter(worker));
  const uri = model.uri.toString();
  const textDocument = { uri };
  const resources: monaco.IDisposable[] = [];
  let disposed = false;
  const settings = {
    typeshedPaths: ["/typeshed"],
    typeCheckingMode: "basic",
    diagnosticMode: "openFilesOnly",
    diagnosticSeverityOverrides: { reportMissingModuleSource: "none" },
  };
  rpc.onRequest("workspace/configuration", ({ items }: { items: { section: string }[] }) =>
    items.map(({ section }) => (section === "python.analysis" ? settings : {})),
  );
  rpc.onRequest("client/registerCapability", () => null);
  rpc.onNotification(
    "textDocument/publishDiagnostics",
    (msg: { uri: string; diagnostics: Diagnostic[]; version?: number }) => {
      if (msg.uri !== uri || disposed || (msg.version != null && msg.version !== model.getVersionId())) return;
      monaco.editor.setModelMarkers(
        model,
        "pyright",
        msg.diagnostics.map(({ range, message, severity }) => ({
          startLineNumber: range.start.line + 1,
          startColumn: range.start.character + 1,
          endLineNumber: range.end.line + 1,
          endColumn: range.end.character + 1,
          message: typeof message === "string" ? message : message.value,
          source: "Pyright",
          severity: severity === 1 ? monaco.MarkerSeverity.Error : monaco.MarkerSeverity.Warning,
        })),
      );
      status("Pyright · " + msg.diagnostics.length + (msg.diagnostics.length === 1 ? " problem" : " problems"));
    },
  );
  rpc.listen();
  worker.onerror = () => status("Pyright unavailable");
  // Closing the editor rejects any hover or completion request still in flight.
  async function requestAt<T>(method: string, p: monaco.Position) {
    try {
      return await rpc.sendRequest<T | null>(method, { textDocument, position: position(p) });
    } catch (error) {
      if (!disposed) throw error;
    }
  }
  async function start() {
    const files = await loadLibraries();
    if (disposed) return;
    await rpc.sendRequest("initialize", {
      processId: null,
      rootUri: "file:///workspace",
      workspaceFolders: [{ name: "workspace", uri: "file:///workspace" }],
      capabilities: {
        workspace: { configuration: true, workspaceFolders: true },
        textDocument: { hover: { contentFormat: ["markdown", "plaintext"] } },
      },
      initializationOptions: { files },
    });
    if (disposed) return;
    await rpc.sendNotification("initialized", {});
    await rpc.sendNotification("workspace/didChangeConfiguration", { settings: { python: { analysis: settings } } });
    if (disposed) return;
    const content = () => ({ version: model.getVersionId(), text: model.getValue() });
    rpc.sendNotification("textDocument/didOpen", { textDocument: { uri, languageId: "python", ...content() } });
    resources.push(
      model.onDidChangeContent(() => {
        const { version, text } = content();
        rpc.sendNotification("textDocument/didChange", { textDocument: { uri, version }, contentChanges: [{ text }] });
      }),
    );
    resources.push(
      monaco.languages.registerCompletionItemProvider("python", {
        triggerCharacters: ["."],
        async provideCompletionItems(doc, p) {
          if (doc !== model) return;
          const reply = await requestAt<CompletionList | CompletionItem[]>("textDocument/completion", p);
          if (disposed || !reply) return;
          const word = doc.getWordUntilPosition(p);
          const range = new monaco.Range(p.lineNumber, word.startColumn, p.lineNumber, p.column);
          return {
            suggestions: (Array.isArray(reply) ? reply : reply.items).map((item) => ({
              label: item.label,
              insertText: item.insertText ?? item.label,
              detail: item.detail,
              sortText: item.sortText,
              kind: monaco.languages.CompletionItemKind.Variable,
              range,
            })),
          };
        },
      }),
      monaco.languages.registerHoverProvider("python", {
        async provideHover(doc, p) {
          if (doc !== model) return;
          const reply = await requestAt<Hover>("textDocument/hover", p);
          if (!reply || disposed) return;
          const parts = Array.isArray(reply.contents) ? reply.contents : [reply.contents];
          return { contents: parts.map((item) => ({ value: typeof item === "string" ? item : item.value })) };
        },
      }),
    );
    status("Pyright · analyzing…");
  }
  start().catch((error) => {
    if (!disposed) status("Pyright failed: " + String(error));
  });
  return () => {
    disposed = true;
    resources.forEach((item) => item.dispose());
    rpc.dispose();
    worker.terminate();
    URL.revokeObjectURL(workerUrl);
  };
}
