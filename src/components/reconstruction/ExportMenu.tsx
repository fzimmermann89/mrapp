import { useState } from "react";
import { Download, ChevronDown, Loader2 } from "lucide-react";
import { call } from "@/api/client";
import { Button } from "@/components/ui/button";
import type { InputFiles } from "@/worker/protocol";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
const dicomName = (index: number) => `IM${String(index + 1).padStart(5, "0")}.dcm`;

/** Save the result as DICOM files in one uncompressed zip archive. */
async function downloadDicom(name: string) {
  const files = await call("dicom", { name });
  const { zipSync } = await import("fflate");
  const archive = zipSync(Object.fromEntries(files.map((file, index) => [dicomName(index), file])), { level: 0 });
  download(new Blob([archive], { type: "application/zip" }), name + ".dicom.zip");
}

function download(blob: Blob, filename: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}

type DirectoryPicker = (options: { mode: "readwrite" }) => Promise<FileSystemDirectoryHandle>;
const pickDirectory = (window as { showDirectoryPicker?: DirectoryPicker }).showDirectoryPicker;

/** Save the result as DICOM files in a folder that the user chooses. */
async function saveDicom(name: string) {
  const folder = await pickDirectory!({ mode: "readwrite" });
  const files = await call("dicom", { name });
  for (const [index, file] of files.entries()) {
    const writable = await (await folder.getFileHandle(dicomName(index), { create: true })).createWritable();
    // the files arrive as copies with buffers of their own
    await writable.write(file as Uint8Array<ArrayBuffer>);
    await writable.close();
  }
}

const formats = { h5: "HDF5", npy: "NumPy", nii: "NIfTI" } as const;

export function ExportMenu({ name, files }: { name: string; files: InputFiles }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const { file, noise, pulseq } = files;
  async function save(task: () => Promise<void>) {
    setError("");
    setBusy(true);
    try {
      await task();
    } catch (reason) {
      if (!(reason instanceof DOMException && reason.name === "AbortError")) setError(String(reason));
    } finally {
      setBusy(false);
    }
  }

  async function image(format: keyof typeof formats) {
    const data = await call("export_image", { format });
    download(new Blob([data as Uint8Array<ArrayBuffer>]), name + "." + format);
  }
  async function script() {
    const filenames = { path: file.name, noise: noise?.name, pulseq: pulseq?.name };
    const data = await call("script", { filenames });
    download(new Blob([data as Uint8Array<ArrayBuffer>], { type: "text/x-python" }), "reconstruct.py");
  }

  return (
    <>
      {error && (
        <span role="alert" className="max-w-48 truncate text-[var(--color-destructive)]" title={error}>
          Export failed: {error}
        </span>
      )}
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button
            aria-label="Export"
            variant="ghost"
            size="sm"
            disabled={busy}
            className="h-6 px-2 text-xs font-medium gap-1 text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)]"
          >
            {busy ? <Loader2 className="animate-spin" /> : <Download />}
            <span className="tablet-up">Export</span>
            <ChevronDown className="opacity-50" />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className="min-w-[100px] [&_[role=menuitem]]:text-xs">
          {(Object.keys(formats) as (keyof typeof formats)[]).map((format) => (
            <DropdownMenuItem key={format} onSelect={() => save(() => image(format))}>
              {formats[format]}
            </DropdownMenuItem>
          ))}
          <DropdownMenuItem onSelect={() => save(() => downloadDicom(name))}>DICOM (zip)</DropdownMenuItem>
          {pickDirectory && (
            <DropdownMenuItem onSelect={() => save(() => saveDicom(name))}>DICOM (folder)</DropdownMenuItem>
          )}
          <DropdownMenuItem onSelect={() => save(script)}>Python script</DropdownMenuItem>
          <DropdownMenuItem onSelect={() => download(file, file.name)}>Input file</DropdownMenuItem>
          {noise && <DropdownMenuItem onSelect={() => download(noise, noise.name)}>Noise file</DropdownMenuItem>}
          {pulseq && <DropdownMenuItem onSelect={() => download(pulseq, pulseq.name)}>Pulseq file</DropdownMenuItem>}
        </DropdownMenuContent>
      </DropdownMenu>
    </>
  );
}
