import type { Progress } from "@/worker/protocol";
import { paramsFor } from "@/algorithms/methods";
import { useEffect, useRef, useState } from "react";
import { useFormContext, useWatch } from "react-hook-form";
import { Upload, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { AlgorithmFields } from "@/components/algorithms/AlgorithmFields";
import type { AlgorithmInfo, Params } from "@/algorithms/schema";
import { demo, downloadZenodoFile } from "./zenodo";

export interface FormValues {
  name: string;
  params: Params;
}

interface Props {
  algorithms: AlgorithmInfo[];
  startup?: Progress;
  onNew: (id: string) => void;
  onEdit: (id: string) => void;
  file: File | null;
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
  file,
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
  const { register, setValue, getValues, control } = useFormContext<FormValues>();
  const selectedParams = useWatch({ control, name: "params" });
  const algorithmInfo = algorithms.find((item) => item.id === selectedParams.algorithm);

  /** Take a measurement: a download that still runs ends, and the name follows the file. */
  function handleFileChange(selectedFile: File) {
    download?.abort();
    setDownloadError("");
    onFile(selectedFile);

    setValue("name", selectedFile.name.replace(/\.[^/.]+$/, ""));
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

  function handleAlgorithmChange(id: string) {
    const algorithm = algorithms.find((item) => item.id === id);
    if (!algorithm) return;
    setValue("params", paramsFor(algorithm, getValues("params")), { shouldDirty: true });
  }

  return (
    <div className="@container max-w-xl mx-auto p-4">
      <form
        onSubmit={(event) => {
          event.preventDefault();
          // a measurement that arrives later would replace the one that is reconstructed
          download?.abort();
          onSubmit();
        }}
        className="space-y-3"
      >
        <div className="sticky top-0 z-10 -mx-4 -mt-4 flex flex-col gap-2 bg-[var(--color-sidebar)] px-4 py-3 @sm:flex-row @sm:items-center @sm:justify-between">
          <h2 className="text-lg font-semibold">Reconstruction</h2>
          {running ? (
            <Button key="cancel" type="button" variant="outline" onClick={onCancel} className="w-full @sm:w-44">
              <Loader2 className="h-4 w-4 animate-spin mr-2" />
              Cancel
            </Button>
          ) : (
            <Button key="run" type="submit" disabled={!ready || !algorithmInfo} className="w-full @sm:w-44">
              Run reconstruction
            </Button>
          )}
        </div>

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
            <span className="truncate">{file?.name ?? "Choose or drop an ISMRMRD, Twix or MR2 file"}</span>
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

          <div className="space-y-1.5">
            <Label htmlFor="name">Output name</Label>
            <Input id="name" {...register("name")} placeholder="Defaults to the file name" />
          </div>

          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center justify-between gap-1">
              <Label htmlFor="algorithm">Reconstruction method</Label>
              {algorithmInfo && (
                <div className="flex gap-1">
                  <Button type="button" size="sm" variant="outline" onClick={() => onEdit(algorithmInfo.id)}>
                    Edit Python
                  </Button>
                  <Button type="button" size="sm" variant="outline" onClick={() => onNew(algorithmInfo.id)}>
                    New method
                  </Button>
                </div>
              )}
            </div>
            <Select value={algorithmInfo?.id ?? ""} onValueChange={handleAlgorithmChange}>
              <SelectTrigger id="algorithm">
                <SelectValue placeholder="Select algorithm" />
              </SelectTrigger>
              <SelectContent>
                {algorithms.map((alg) => (
                  <SelectItem key={alg.id} value={alg.id}>
                    {alg.name}
                    {alg.id.startsWith("local_") ? " · Local" : ""}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            {algorithmInfo && (
              <p className="min-h-8 text-xs text-[var(--color-muted-foreground)]">{algorithmInfo.description}</p>
            )}
          </div>

          {algorithmInfo && (
            <AlgorithmFields key={algorithmInfo.id} algorithm={algorithmInfo} embeddedTrajectory={embeddedTrajectory} />
          )}
        </fieldset>
      </form>
    </div>
  );
}
