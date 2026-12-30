import { useEffect, useRef, useState } from "react";
import * as monaco from "monaco-editor/esm/vs/editor/editor.api.js";
import "monaco-editor/esm/vs/basic-languages/python/python.contribution.js";
import "monaco-editor/esm/vs/editor/contrib/suggest/browser/suggestController.js";
import "monaco-editor/esm/vs/editor/contrib/hover/browser/hoverContribution.js";
import "monaco-editor/esm/vs/editor/contrib/find/browser/findController.js";
import EditorWorker from "monaco-editor/esm/vs/editor/editor.worker.js?worker";
import { Button } from "@/components/ui/button";
import { connect } from "./pyright";

self.MonacoEnvironment = { getWorker: () => new EditorWorker() };

interface Props {
  id: string;
  source: string;
  original?: string;
  title?: string;
  loading?: string;
  onNew: (source: string) => void;
  onDelete: () => void;
  onClose: () => void;
  onSave: (source: string) => Promise<void>;
}

export default function Editor({ id, source, original, title, loading, onNew, onDelete, onClose, onSave }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const host = useRef<HTMLDivElement>(null);
  const editor = useRef<monaco.editor.IStandaloneCodeEditor | null>(null);
  const [status, setStatus] = useState("Starting Pyright…");
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const [waiting, setWaiting] = useState(false);
  const [dirty, setDirty] = useState(false);
  const save = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const modal = dialog.current!;
    modal.showModal();
    const model = monaco.editor.createModel(source, "python", monaco.Uri.file("/workspace/" + id + ".py"));
    model.onDidChangeContent(() => {
      setDirty(model.getValue() !== source);
      setWaiting(false);
    });
    const instance = monaco.editor.create(host.current!, {
      model,
      automaticLayout: true,
      minimap: { enabled: false },
      fontSize: 14,
      scrollBeyondLastLine: false,
      theme:
        document.documentElement.style.colorScheme === "dark" ||
        (document.documentElement.style.colorScheme === "light dark" &&
          matchMedia("(prefers-color-scheme: dark)").matches)
          ? "vs-dark"
          : "vs",
    });
    editor.current = instance;
    const stop = connect(model, setStatus);
    instance.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.KeyS, () => save.current?.click());
    instance.focus();
    return () => {
      stop();
      instance.dispose();
      model.dispose();
      modal.close();
    };
  }, [source, id]);
  useEffect(() => {
    if (waiting && !loading) {
      setWaiting(false);
      save.current?.click();
    }
  }, [waiting, loading]);
  function close() {
    if (!saving && ((!dirty && title) || confirm("Discard unsaved Python changes?"))) onClose();
  }
  function restore() {
    const instance = editor.current!;
    instance.pushUndoStop();
    instance.executeEdits("restore", [{ range: instance.getModel()!.getFullModelRange(), text: original! }]);
    instance.pushUndoStop();
    instance.focus();
  }
  async function apply() {
    if (loading) return setWaiting(!waiting);
    editor.current!.updateOptions({ readOnly: true });
    setSaving(true);
    setError("");
    try {
      await onSave(editor.current!.getValue());
    } catch (e) {
      editor.current?.updateOptions({ readOnly: false });
      setError(String(e).split("\n").slice(-6).join("\n"));
      setSaving(false);
    }
  }
  return (
    <dialog
      ref={dialog}
      aria-label="Edit reconstruction"
      onCancel={(event) => {
        event.preventDefault();
        close();
      }}
      className="m-auto h-[92dvh] w-[96vw] max-w-6xl rounded-lg border bg-[var(--color-background)] text-[var(--color-foreground)] backdrop:bg-black/50"
    >
      <div className="flex h-full flex-col">
        <header className="flex flex-wrap items-center gap-2 border-b p-3">
          <strong className="mr-auto truncate">
            {title ?? "New method"}
            {dirty ? " •" : ""}
          </strong>
          {title && (
            <Button variant="outline" disabled={saving} onClick={() => onNew(editor.current!.getValue())}>
              New from copy
            </Button>
          )}
          {original && (
            <Button variant="outline" disabled={saving} onClick={restore}>
              Restore default
            </Button>
          )}
          {!original && title && (
            <Button
              variant="outline"
              disabled={saving}
              onClick={() => {
                if (confirm("Delete this local method and its edits?")) onDelete();
              }}
            >
              Delete method
            </Button>
          )}
          <Button variant="outline" disabled={saving} onClick={close}>
            Cancel
          </Button>
          <Button ref={save} disabled={saving} onClick={apply}>
            {saving ? "Checking…" : waiting ? "Cancel save" : "Save locally"}
          </Button>
        </header>
        {(!title || waiting) && (
          <p className="border-b px-3 py-2 text-sm" role="status">
            {waiting
              ? loading + " · Will save when Python is ready. Editing cancels the queued save."
              : 'Edit "name" to label your new method. The source method stays unchanged.'}
          </p>
        )}
        <div ref={host} className="min-h-0 flex-1" />
        {error && (
          <pre role="alert" className="max-h-40 overflow-auto whitespace-pre-wrap p-3 text-[var(--color-destructive)]">
            {error}
          </pre>
        )}
        <footer className="flex flex-wrap justify-between gap-2 border-t p-3 text-xs">
          <span role="status">{status}</span>
          <span>Ctrl/⌘ S · Saving runs Python to update the form. Only save code you trust.</span>
        </footer>
      </div>
    </dialog>
  );
}
