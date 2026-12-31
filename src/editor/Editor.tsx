import { useEffect, useRef, useState } from "react";
import * as monaco from "monaco-editor/esm/vs/editor/editor.api.js";
import "monaco-editor/esm/vs/basic-languages/python/python.contribution.js";
import "monaco-editor/esm/vs/editor/contrib/suggest/browser/suggestController.js";
import "monaco-editor/esm/vs/editor/contrib/hover/browser/hoverContribution.js";
import "monaco-editor/esm/vs/editor/contrib/find/browser/findController.js";
import EditorWorker from "monaco-editor/esm/vs/editor/editor.worker.js?worker";
import { Button } from "@/components/ui/button";
import { Ellipsis, X } from "lucide-react";
import {
  DropdownMenu,
  DropdownMenuTrigger,
  DropdownMenuContent,
  DropdownMenuItem,
} from "@/components/ui/dropdown-menu";
import { connect } from "./pyright";

self.MonacoEnvironment = { getWorker: () => new EditorWorker() };

const phone = matchMedia("(max-width: 640px), (pointer: coarse) and (max-height: 500px)");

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
  const [compact, setCompact] = useState(phone.matches);
  useEffect(() => {
    const update = () => setCompact(phone.matches);
    phone.addEventListener("change", update);
    return () => phone.removeEventListener("change", update);
  }, []);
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
    if (!matchMedia("(pointer: coarse)").matches) instance.focus();
    return () => {
      stop();
      instance.dispose();
      model.dispose();
      modal.close();
    };
  }, [source, id]);
  useEffect(() => {
    const instance = editor.current!;
    const modal = dialog.current!;
    instance.updateOptions({
      folding: !compact,
      lineNumbersMinChars: compact ? 2 : 5,
      lineDecorationsWidth: compact ? 8 : 10,
      overviewRulerLanes: compact ? 0 : 3,
      wordWrap: compact ? "on" : "off",
      wrappingIndent: compact ? "indent" : "same",
      scrollbar: { verticalScrollbarSize: compact ? 6 : 14, horizontalScrollbarSize: compact ? 6 : 12 },
    });
    // The soft keyboard can cover part of the layout viewport even with dvh.
    const viewport = window.visualViewport;
    if (!compact || !viewport) return;
    function resize() {
      if (!viewport || viewport.scale !== 1) return;
      modal.style.height = viewport.height + "px";
      modal.style.top = viewport.offsetTop + "px";
      instance.layout();
      const position = instance.getPosition();
      if (position) instance.revealPositionInCenterIfOutsideViewport(position);
    }
    resize();
    viewport.addEventListener("resize", resize);
    viewport.addEventListener("scroll", resize);
    return () => {
      viewport.removeEventListener("resize", resize);
      viewport.removeEventListener("scroll", resize);
      modal.style.height = "";
      modal.style.top = "";
    };
  }, [compact, source, id]);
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
    if (!matchMedia("(pointer: coarse)").matches) instance.focus();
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
  function deleteMethod() {
    if (confirm("Delete this local method and its edits?")) onDelete();
  }
  const actions = [];
  if (title) actions.push({ label: "New from copy", run: () => onNew(editor.current!.getValue()) });
  if (original) actions.push({ label: "Restore default", run: restore });
  else if (title) actions.push({ label: "Delete method", run: deleteMethod });
  const warning = "Saving runs Python to update the form. Only save code you trust.";
  const problems = status.match(/(\d+) problem/)?.[1];
  const layout = compact
    ? "fixed inset-x-0 top-0 m-0 h-dvh max-h-none w-screen max-w-none border-0 rounded-none"
    : "m-auto h-[92dvh] w-[96vw] max-w-6xl rounded-lg border";
  return (
    <dialog
      ref={dialog}
      aria-label="Edit reconstruction"
      onCancel={(event) => {
        event.preventDefault();
        close();
      }}
      className={layout + " bg-[var(--color-background)] text-[var(--color-foreground)] backdrop:bg-black/50"}
    >
      <div className="flex h-full flex-col">
        <header
          className={
            compact
              ? "flex shrink-0 items-center gap-1 border-b pr-1"
              : "flex flex-wrap items-center gap-2 border-b p-3"
          }
        >
          {compact && (
            <Button
              variant="ghost"
              className="size-11 p-0 shrink-0"
              aria-label="Cancel"
              disabled={saving}
              onClick={close}
            >
              <X />
            </Button>
          )}
          <strong className="mr-auto min-w-0 truncate">
            {title ?? "New method"}
            {dirty ? " •" : ""}
          </strong>
          {compact ? (
            <>
              {((problems && problems !== "0") || /failed|unavailable/.test(status)) && (
                <span role="status" className="text-xs text-[var(--color-destructive)]">
                  {problems ?? "!"}
                </span>
              )}
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <Button
                    variant="ghost"
                    className="size-11 p-0 shrink-0"
                    aria-label="Editor options"
                    disabled={saving}
                  >
                    <Ellipsis />
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent
                  container={dialog.current}
                  align="end"
                  className="max-w-64 max-h-[var(--radix-dropdown-menu-content-available-height)] overflow-auto"
                >
                  {actions.map(({ label, run }) => (
                    <DropdownMenuItem className="min-h-11" key={label} onSelect={run}>
                      {label}
                    </DropdownMenuItem>
                  ))}
                  <p className="border-t px-2 py-1 text-xs" role="status">
                    {status}
                  </p>
                  <p className="px-2 py-1 text-xs">{warning}</p>
                </DropdownMenuContent>
              </DropdownMenu>
            </>
          ) : (
            <>
              {actions.map(({ label, run }) => (
                <Button variant="outline" key={label} disabled={saving} onClick={run}>
                  {label}
                </Button>
              ))}
              <Button variant="outline" disabled={saving} onClick={close}>
                Cancel
              </Button>
            </>
          )}
          <Button
            ref={save}
            disabled={saving}
            className={compact ? "h-11 shrink-0 px-3" : undefined}
            aria-label={!saving && !waiting ? "Save locally" : undefined}
            onPointerDown={(event) => {
              if (compact) event.preventDefault();
            }}
            onClick={apply}
          >
            {saving ? "Checking…" : waiting ? "Cancel save" : compact ? "Save" : "Save locally"}
          </Button>
        </header>
        {(!title || waiting) && (
          <p className="border-b px-3 py-2 text-sm" role="status">
            {waiting
              ? loading + " · Will save when Python is ready. Editing cancels the queued save."
              : compact
                ? 'Edit "name" to label this method.'
                : 'Edit "name" to label your new method. The source method stays unchanged.'}
          </p>
        )}
        <div ref={host} className="min-h-0 flex-1" />
        {error && (
          <pre
            role="alert"
            className="max-h-24 sm:max-h-40 overflow-auto whitespace-pre-wrap p-3 text-[var(--color-destructive)]"
          >
            {error}
          </pre>
        )}
        {!compact && (
          <footer className="flex flex-wrap justify-between gap-2 border-t p-3 text-xs">
            <span role="status">{status}</span>
            <span>Ctrl/⌘ S · {warning}</span>
          </footer>
        )}
      </div>
    </dialog>
  );
}
