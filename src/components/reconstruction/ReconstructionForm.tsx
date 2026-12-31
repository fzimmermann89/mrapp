import type { Progress } from "@/worker/protocol";
import { originals, paramsFor, sourceFor } from "@/algorithms/methods";
import { useEffect, useRef, useState } from "react";
import { useFormContext, useWatch } from "react-hook-form";
import { Upload, Loader2, CodeXml, Plus } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Hint } from "@/components/ui/tooltip";
import { Label, SettingLabel } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { AlgorithmFields } from "@/components/algorithms/AlgorithmFields";
import type { AlgorithmInfo, Params } from "@/algorithms/schema";
import { demo, downloadZenodoFile } from "./zenodo";

export interface FormValues {
  params: Params;
}

interface Props {
  algorithms: AlgorithmInfo[];
  startup?: Progress;
  loadError?: string;
  onNew: (id: string) => void;
  onEdit: (id: string) => void;
  file: File | null;
  noise?: File;
  pulseq?: File;
  onAuxiliary: (kind: "noise" | "pulseq", file?: File) => void;
  onFile: (file: File) => void;
  /** Whether a reconstruction can start: nothing is running and the measurement is loaded, or will be for another device. */
  ready: boolean;
  running: boolean;
  onCancel: () => void;
  onSubmit: () => void;
}

export function ReconstructionForm({
  algorithms,
  onEdit,
  onNew,
  startup,
  loadError,
  file,
  noise,
  pulseq,
  onAuxiliary,
  onFile,
  ready,
  running,
  onCancel,
  onSubmit,
}: Props) {
  const [link, setLink] = useState("");
  const [download, setDownload] = useState<AbortController | null>(null);
  const [downloadError, setDownloadError] = useState("");
  const fileInputRef = useRef<HTMLInputElement>(null);
  const embeddedTrajectory = file?.name.toLowerCase().endsWith(".mr2") ?? false;
  const { setValue, getValues, control } = useFormContext<FormValues>();
  const selectedParams = useWatch({ control, name: "params" });
  const algorithmInfo = algorithms.find((item) => item.id === selectedParams.algorithm);

  function handleFileChange(selectedFile: File) {
    download?.abort();
    setDownloadError("");
    onFile(selectedFile);
  }

  // a measurement can be dropped anywhere on the page
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    window.addEventListener("dragover", (event) => event.preventDefault(), { signal });
    window.addEventListener(
      "drop",
      (event) => {
        event.preventDefault();
        const dropped = event.dataTransfer?.files[0];
        if (dropped && !running) handleFileChange(dropped);
      },
      { signal },
    );
    return () => controller.abort();
  });

  async function fetchMeasurement(
    get: (signal: AbortSignal) => Promise<File> = (signal) => downloadZenodoFile(link, signal),
  ) {
    const controller = new AbortController();
    setDownload(controller);
    setDownloadError("");
    try {
      const measurement = await get(controller.signal);
      if (!controller.signal.aborted) handleFileChange(measurement);
    } catch (error) {
      if (!controller.signal.aborted && error instanceof Error) setDownloadError(error.message);
    } finally {
      setDownload(null);
    }
  }

  // A method with only one supported device should not change the user's preference.
  const preferredDevice = useRef<unknown>(undefined);
  function handleAlgorithmChange(id: string) {
    if (id === "new" && algorithmInfo) return onNew(algorithmInfo.id);
    const algorithm = algorithms.find((item) => item.id === id);
    if (!algorithm) return;
    const previous = getValues("params");
    const devices = algorithmInfo?.fields.find((field) => field.key === "device")?.enum;
    if (devices && devices.length > 1) preferredDevice.current = previous.device;
    const device = preferredDevice.current ?? previous.device;
    setValue("params", paramsFor(algorithm, { ...previous, device }), { shouldDirty: true });
  }

  return (
    <div className="@container max-w-xl mx-auto px-4 pt-4">
      <form
        onSubmit={(event) => {
          event.preventDefault();
          // a measurement that arrives later would replace the one that is reconstructed
          download?.abort();
          onSubmit();
        }}
        className="space-y-3"
      >
        <fieldset disabled={running} className="min-w-0 space-y-3">
          <input
            ref={fileInputRef}
            type="file"
            aria-label="Measurement file"
            accept=".h5,.ismrmrd,.mr2,.mrd,.dat"
            onChange={(e) => {
              if (e.target.files?.[0]) handleFileChange(e.target.files[0]);
              e.target.value = "";
            }}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center justify-center gap-2 w-full border border-dashed border-[var(--color-input)] rounded-md p-3 text-sm hover:border-brand disabled:pointer-events-none disabled:opacity-50"
          >
            <Upload size={17} className="shrink-0 text-[var(--color-accent)]" />
            <span className="truncate">{file?.name ?? "Choose or drop a measurement"}</span>
          </button>
          <div className="flex gap-2">
            <Input
              className="min-w-0"
              aria-label="Public Zenodo file link"
              placeholder="Or a Zenodo file link"
              value={link}
              disabled={!!download}
              onChange={(event) => {
                setLink(event.target.value.trim());
                setDownloadError("");
              }}
              onKeyDown={(event) => {
                if (event.key !== "Enter") return;
                event.preventDefault();
                if (link) void fetchMeasurement();
              }}
            />
            <Button
              type="button"
              variant="outline"
              className="w-20 shrink-0"
              disabled={!link && !download}
              onClick={() => (download ? download.abort() : fetchMeasurement())}
            >
              {download ? "Cancel" : "Load"}
            </Button>
          </div>
          <button
            type="button"
            className="text-xs text-[var(--color-muted-foreground)] underline underline-offset-2 hover:text-[var(--color-foreground)] disabled:opacity-50"
            title={demo.source}
            disabled={!!download}
            onClick={() => void fetchMeasurement(demo.load)}
          >
            Load demo data: {demo.label}
          </button>
          {downloadError && (
            <p role="alert" className="text-xs text-[var(--color-destructive)]">
              {downloadError}
            </p>
          )}

          {loadError && (
            <p role="alert" className="text-sm break-words text-[var(--color-destructive)]">
              {loadError}
            </p>
          )}
          {algorithmInfo && (
            <div className="space-y-1.5">
              <SettingLabel htmlFor="algorithm" hint={algorithmInfo.description}>
                Method
              </SettingLabel>
              <div className="flex items-stretch rounded-md border border-[var(--color-input)] shadow-[var(--shadow-sm)] [&>button:first-child]:border-0 [&>button:first-child]:shadow-none [&>button:first-child]:min-w-0">
                <Select value={algorithmInfo.id} onValueChange={handleAlgorithmChange}>
                  <SelectTrigger id="algorithm">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent
                    footer={
                      <SelectItem value="new" textValue={"New from " + algorithmInfo.name}>
                        <span className="flex items-center gap-1.5 text-[var(--color-accent)]">
                          <Plus size={15} /> New from {algorithmInfo.name}…
                        </span>
                      </SelectItem>
                    }
                  >
                    {algorithms.map((alg) => (
                      <SelectItem key={alg.id} value={alg.id}>
                        {alg.name}
                        {alg.id.startsWith("local_")
                          ? " · Local"
                          : sourceFor(alg.id) !== originals[alg.id]
                            ? " · Edited"
                            : ""}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <Hint text="Edit Python code">
                  <button
                    type="button"
                    aria-label={`Edit ${algorithmInfo.name} code`}
                    onClick={() => onEdit(algorithmInfo.id)}
                    className="grid w-11 shrink-0 place-items-center rounded-r-md border-l border-[var(--color-input)] text-[var(--color-muted-foreground)] hover:bg-[var(--color-muted)] hover:text-[var(--color-accent)]"
                  >
                    <CodeXml size={18} />
                  </button>
                </Hint>
              </div>
            </div>
          )}

          {algorithmInfo && (
            <AlgorithmFields key={algorithmInfo.id} algorithm={algorithmInfo} embeddedTrajectory={embeddedTrajectory} />
          )}
          {file && !embeddedTrajectory && selectedParams.trajectory_calculator === "pulseq" && (
            <AuxiliaryFile
              label="Pulseq file"
              accept=".seq"
              file={pulseq}
              onChange={(value) => onAuxiliary("pulseq", value)}
            />
          )}
          {file && (
            <details className="text-sm" open={noise ? true : undefined}>
              <summary className="cursor-pointer">Noise prewhitening</summary>
              <AuxiliaryFile
                label="Noise file"
                accept=".h5,.mr2,.ismrmrd"
                file={noise}
                onChange={(value) => onAuxiliary("noise", value)}
              />
            </details>
          )}
        </fieldset>
        <div className="sticky bottom-0 z-10 -mx-4 space-y-3 border-t bg-[var(--color-sidebar)] px-4 py-3 pb-[max(0.75rem,env(safe-area-inset-bottom))]">
          {startup && (
            <div className="space-y-1 text-xs text-[var(--color-muted-foreground)]">
              <div role="status">{startup.stage}</div>
              <progress
                aria-label="Loading reconstruction tools"
                className="block h-1.5 w-full accent-brand"
                value={startup.completed}
                max={startup.total}
              />
            </div>
          )}
          {running ? (
            <Button key="cancel" type="button" variant="outline" onClick={onCancel} className="w-full">
              <Loader2 className="h-4 w-4 animate-spin mr-2" />
              Cancel
            </Button>
          ) : (
            <Button key="run" type="submit" disabled={!ready || !algorithmInfo} className="w-full">
              Run reconstruction
            </Button>
          )}
        </div>
      </form>
    </div>
  );
}

function AuxiliaryFile({
  label,
  accept,
  file,
  onChange,
}: {
  label: string;
  accept: string;
  file?: File;
  onChange: (file?: File) => void;
}) {
  const id = "file-" + label.split(" ")[0].toLowerCase();
  return (
    <div className="mt-2 space-y-1.5">
      <Label htmlFor={id}>{label}</Label>
      {file ? (
        <div className="flex items-center justify-between gap-2">
          <span className="truncate text-sm">{file.name}</span>
          <Button type="button" size="sm" variant="outline" onClick={() => onChange()}>
            Remove
          </Button>
        </div>
      ) : (
        <Input id={id} type="file" accept={accept} onChange={(event) => onChange(event.target.files?.[0])} />
      )}
    </div>
  );
}
