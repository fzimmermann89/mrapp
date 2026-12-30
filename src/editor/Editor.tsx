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
  original: string;
  onClose: () => void;
  onSave: (source: string) => Promise<void>;
}

export default function Editor({ id, source, original, onClose, onSave }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const host = useRef<HTMLDivElement>(null);
  const editor = useRef<monaco.editor.IStandaloneCodeEditor | null>(null);
  const [status, setStatus] = useState("Starting Pyright…");
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const save = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const modal = dialog.current!;
    modal.showModal();
    const model = monaco.editor.createModel(source, "python", monaco.Uri.file("/workspace/" + id + ".py"));
    const instance = monaco.editor.create(host.current!, {
      model,
      automaticLayout: true,
      minimap: { enabled: false },
      fontSize: 14,
      scrollBeyondLastLine: false,
      theme:
        getComputedStyle(document.documentElement).colorScheme === "dark" || matchMedia("(prefers-color-scheme: dark)").matches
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
  async function apply() {
    setSaving(true);
    setError("");
    try {
      await onSave(editor.current!.getValue());
    } catch (e) {
      setError(String(e));
      setSaving(false);
    }
  }
  return (
    <dialog
      ref={dialog}
      aria-label="Edit reconstruction"
      onCancel={(event) => {
        event.preventDefault();
        if (!saving) onClose();
      }}
      className="m-auto h-[92dvh] w-[96vw] max-w-6xl rounded-lg border bg-[var(--color-background)] text-[var(--color-foreground)] backdrop:bg-black/50"
    >
      <div className="flex h-full flex-col">
        <header className="flex flex-wrap items-center gap-2 border-b p-3">
          <strong className="mr-auto font-mono">{id}.py</strong>
          <Button variant="outline" disabled={saving} onClick={() => editor.current!.setValue(original)}>
            Restore default
          </Button>
          <Button variant="outline" disabled={saving} onClick={onClose}>
            Cancel
          </Button>
          <Button ref={save} disabled={saving} onClick={apply}>
            {saving ? "Checking…" : "Save locally"}
          </Button>
        </header>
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
