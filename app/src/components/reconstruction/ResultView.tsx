import { Activity, useState, type ReactNode } from "react";
import { Download, ChevronDown, Loader2, AlertCircle } from "lucide-react";
import { zipSync } from "fflate";
import { call } from "@/api/client";
import { JobsButton } from "@/components/layout/MainLayout";
import { Button } from "@/components/ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { optionLabel, visibleParams } from "@/components/algorithms/registry";
import { VolumeViewer } from "@/components/viewer/VolumeViewer";
import { KSpaceViewer } from "@/components/viewer/KSpaceViewer";
import type { AlgorithmInfo, Params, SignalModel } from "@/algorithms/schema";
import type { InputInfo, Progress, ResultInfo } from "@/worker/protocol";

/** The state of the reconstruction. The ids name the measurement and the result in the queries of the viewers. */
export interface Reconstruction {
  name: string;
  params: Params;
  status: "idle" | "running" | "finished" | "failed";
  result?: ResultInfo & { id: string };
  error?: string;
}

interface Props {
  algorithms: AlgorithmInfo[];
  /** What the worker computes on, or nothing while it starts. */
  engine?: string;
  /** The loaded measurement, the reason it could not be read, or nothing while it loads. */
  input?: (InputInfo & { id: string }) | { error: string };
  hasFile: boolean;
  reconstruction: Reconstruction;
  progress?: Progress;
  raw: boolean;
  onRaw: (raw: boolean) => void;
  onCancel: () => void;
}

function formatParamLabel(key: string): string {
  return key.replace(/_/g, " ").replace(/^\w/, (char) => char.toUpperCase());
}

function describeSignal({ model, ...values }: SignalModel, algorithm?: AlgorithmInfo) {
  const signal = algorithm?.signal_models.find((item) => item.model === model);
  const rows = [{ label: "Signal model", value: signal?.label ?? model }];
  for (const [key, value] of Object.entries(values)) {
    const field = signal?.parameters.find((item) => item.key === key);
    rows.push({
      label: field?.title ?? key,
      value: typeof value === "object" ? `${value.minimum}–${value.maximum}, ${value.samples} ${value.spacing}` : String(value),
    });
  }
  return rows;
}

function describeParams(params: Params, algorithms: AlgorithmInfo[]) {
  const algorithm = algorithms.find((item) => item.id === params.algorithm);
  const solver = params.algorithm === "quantitative" ? algorithms.find((item) => item.id === params.reconstruction) : undefined;
  const rows = visibleParams(params, algorithms)
    .filter(([key, value]) => value != null && key !== "signal_model")
    .flatMap(([key, value]) => {
      const field = algorithm?.fields.find((field) => field.key === key) ?? solver?.fields.find((field) => field.key === key);
      const post = field?.group === "postprocessing";
      if (post && value === "none") return [];
      if (key === "times_ms" && !String(value).trim()) return { label: "Acquisition times", value: "From header" };
      return {
        label: post ? `Postprocessing / ${field.title}` : (field?.title ?? formatParamLabel(key)),
        value: key === "reconstruction" && solver ? solver.name : field?.enum ? optionLabel(field, String(value)) : String(value),
      };
    });
  if (params.signal_model) rows.push(...describeSignal(params.signal_model, algorithm));
  return rows;
}

const formats = { ismrmrd: "ISMRMRD", twix: "Twix", mr2: "MR2" };
/** What the last four axes of the k-space data count. */
const axes = [" coils", " k2", " k1", " k0"];

const dicomName = (index: number) => `IM${String(index + 1).padStart(5, "0")}.dcm`;

/** Save the result as DICOM files in one uncompressed zip archive. */
async function downloadDicom(name: string) {
  const files = await call("dicom", { name });
  const archive = zipSync(Object.fromEntries(files.map((file, index) => [dicomName(index), file])), { level: 0 });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([archive], { type: "application/zip" }));
  link.download = `${name}_dicom.zip`;
  link.click();
  URL.revokeObjectURL(link.href);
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

export function ResultView({ algorithms, engine, input, hasFile, reconstruction, progress, raw, onRaw, onCancel }: Props) {
  const { name, params, status, result, error } = reconstruction;
  const [exportError, setExportError] = useState("");
  const save = (write: (name: string) => Promise<void>) => {
    setExportError("");
    // the user may close the dialog that asks for the folder
    write(name).catch((reason: Error) => setExportError(reason.name === "AbortError" ? "" : reason.message));
  };
  const measurement = input && "id" in input ? input : undefined;
  const showRaw = raw && !!measurement;
  const showImage = !showRaw && !!result;

  const algorithmInfo = algorithms.find((alg) => alg.id === params.algorithm);
  const paramRows = describeParams(params, algorithms);
  const failure = status === "failed" ? { title: "Reconstruction failed", text: error } : input && "error" in input ? { title: "Could not read the file", text: input.error } : undefined;

  const renderHeader = (controls?: ReactNode) => (
    <header className="job-header shrink-0 min-h-11 px-3 py-1 border-b flex flex-wrap items-center gap-x-2 gap-y-1 bg-[var(--color-background)] text-xs text-[var(--color-muted-foreground)]">
      <div className="job-meta flex items-center min-w-0 gap-2">
        <JobsButton />
        <h2 className="text-sm font-medium truncate min-w-0 text-[var(--color-foreground)]" title={name}>
          {name}
        </h2>
        {status !== "idle" && (
          <TooltipProvider delayDuration={200}>
            <Tooltip>
              <TooltipTrigger asChild>
                <span tabIndex={0} className="shrink-0 max-w-[45%] truncate cursor-help hover:text-[var(--color-foreground)]">
                  {algorithmInfo?.name}
                </span>
              </TooltipTrigger>
              <TooltipContent side="bottom" className="text-xs max-w-[min(360px,95vw)]">
                <div className="space-y-1">
                  <p className="text-[var(--color-muted-foreground)] text-xs">{algorithmInfo?.description}</p>
                  <div className="space-y-0.5 pt-1 mt-1 border-t border-[var(--color-border)]">
                    {paramRows.map((row) => (
                      <div key={row.label} className="flex items-center justify-between gap-2 text-xs">
                        <span className="text-[var(--color-muted-foreground)]">{row.label}</span>
                        <span className="font-mono">{row.value}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </TooltipContent>
            </Tooltip>
          </TooltipProvider>
        )}
        {result && <span className="shrink-0 tabular-nums" title="Duration of the reconstruction">{result.seconds.toFixed(1)} s</span>}
      </div>
      {measurement && (
        <div className="flex shrink-0 rounded bg-[var(--color-muted)] p-0.5">
          {[false, true].map((kspace) => (
            <button
              key={String(kspace)}
              className="rounded px-2 h-6 font-medium aria-pressed:bg-brand aria-pressed:text-white disabled:opacity-50"
              aria-pressed={raw === kspace}
              // the worker answers no request for a plane while it reconstructs
              disabled={kspace && status === "running"}
              onClick={() => onRaw(kspace)}
            >
              {kspace ? "K-space" : result ? "Image" : "Status"}
            </button>
          ))}
        </div>
      )}
      {controls ?? <div className="viewer-toolbar flex-1 min-w-0" />}
      <div className="job-actions ml-auto flex items-center gap-1 shrink-0">
        <span className="job-device shrink-0" title="What the worker runs on. The device setting takes effect with the next reconstruction.">
          {engine ?? "Starting…"}
        </span>
        {exportError && (
          <span role="alert" className="max-w-48 truncate text-[var(--color-destructive)]" title={exportError}>
            Export failed: {exportError}
          </span>
        )}
        {result && (
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button
                variant="ghost"
                size="sm"
                className="h-6 px-2 text-xs font-medium gap-1 text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)]"
              >
                <Download aria-label="Export" className="w-3 h-3" />
                <span className="tablet-up">Export</span>
                <ChevronDown className="w-2.5 h-2.5 opacity-50" />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="min-w-[100px]">
              <DropdownMenuItem className="text-xs" onSelect={() => save(downloadDicom)}>
                DICOM (zip)
              </DropdownMenuItem>
              {pickDirectory && (
                <DropdownMenuItem className="text-xs" onSelect={() => save(saveDicom)}>
                  DICOM (folder)
                </DropdownMenuItem>
              )}
            </DropdownMenuContent>
          </DropdownMenu>
        )}
      </div>
    </header>
  );

  const renderStatus = () => (
    <div className="flex-1 overflow-hidden relative">
      {status === "running" ? (
        <div className="h-full flex flex-col items-center justify-center text-[var(--color-muted-foreground)] gap-2">
          {progress?.iteration != null && progress.iterations ? (
            <progress aria-label="Reconstruction iterations" className="w-56 h-2 accent-primary" value={progress.iteration} max={progress.iterations} />
          ) : (
            <Loader2 className="h-6 w-6 animate-spin" />
          )}
          <p role="status" className="text-sm">
            {progress?.stage ?? "Starting"}
            {progress?.iteration != null && progress.iterations ? ` ${progress.iteration}/${progress.iterations}` : ""}
          </p>
          <Button size="sm" variant="outline" onClick={onCancel}>
            Cancel
          </Button>
        </div>
      ) : failure ? (
        <div className="h-full flex flex-col items-center justify-center text-[var(--color-destructive)] p-6 gap-2">
          <AlertCircle className="h-6 w-6" />
          <p className="text-sm font-medium">{failure.title}</p>
          <div className="w-full max-w-2xl mt-2 bg-[var(--color-destructive)]/5 rounded border border-[var(--color-destructive)]/20 p-3 overflow-auto max-h-[50vh]">
            <pre className="text-xs font-mono whitespace-pre-wrap break-all text-[var(--color-destructive)]">{failure.text}</pre>
          </div>
        </div>
      ) : (
        <div className="h-full flex flex-col items-center justify-center text-center text-[var(--color-muted-foreground)] p-6 gap-2">
          {hasFile && !measurement && <Loader2 className="h-6 w-6 animate-spin" />}
          <p role="status" className="text-sm">
            {measurement
              ? `Loaded ${formats[measurement.format]} k-space ${measurement.shape.map((size, i) => `${size}${axes[i - measurement.shape.length + 4] ?? ""}`).join(" × ")}`
              : hasFile
                ? "Reading the file"
                : "Choose a measurement file to reconstruct"}
          </p>
          {!hasFile && (
            <>
              <p className="max-w-sm text-xs">
                ISMRMRD (.h5, .mrd), Siemens Twix (.dat) or MR2 (.mr2). The measurement stays on this device: all of the reconstruction runs in the browser.
              </p>
              <Button variant="outline" popoverTarget="jobs" className="min-[901px]:hidden">
                Choose a file
              </Button>
            </>
          )}
        </div>
      )}
    </div>
  );

  return (
    <div className="h-full flex flex-col @container/job" data-status={status} data-shape={result?.shape.join()}>
      {result && (
        <Activity mode={showImage ? "visible" : "hidden"}>
          <VolumeViewer key={result.id} id={result.id} resultShape={result.shape} renderHeader={showImage ? renderHeader : () => null} />
        </Activity>
      )}
      {!showImage && !showRaw && renderHeader()}
      {showRaw && <KSpaceViewer key={measurement.id} jobId={measurement.id} renderHeader={renderHeader} />}
      {!showImage && !showRaw && renderStatus()}
    </div>
  );
}
