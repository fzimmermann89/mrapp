import { Activity, lazy, Suspense, type ReactNode } from "react";
import { Loader2, AlertCircle, SlidersHorizontal } from "lucide-react";
import { ExportMenu } from "./ExportMenu";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { optionLabel } from "@/components/algorithms/registry";
import type { AlgorithmInfo, Params } from "@/algorithms/schema";
import type { InputFiles, InputInfo, Progress, ResultInfo } from "@/worker/protocol";

const VolumeViewer = lazy(() => import("@/components/viewer/VolumeViewer").then((m) => ({ default: m.VolumeViewer })));
const KSpaceViewer = lazy(() => import("@/components/viewer/KSpaceViewer").then((m) => ({ default: m.KSpaceViewer })));

/** The state of the reconstruction. The ids name the measurement and the result in the queries of the viewers. */
export interface Reconstruction {
  name: string;
  files?: InputFiles;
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
  onSettings: () => void;
  reconstruction: Reconstruction;
  progress?: Progress;
  raw: boolean;
  onRaw: (raw: boolean) => void;
  onCancel: () => void;
}

function formatParamLabel(key: string): string {
  return key.replace(/_/g, " ").replace(/^\w/, (char) => char.toUpperCase());
}

function describeParams(params: Params, algorithms: AlgorithmInfo[]) {
  const method = algorithms.find((item) => item.id === params.algorithm);
  return Object.entries(params)
    .filter(([key]) => key !== "algorithm")
    .map(([key, value]) => {
      const field = method?.fields.find((item) => item.key === key);
      return {
        label: field?.title ?? formatParamLabel(key),
        value: field?.enum ? optionLabel(field, String(value)) : String(value),
      };
    });
}

const formats = { ismrmrd: "ISMRMRD", twix: "Twix", mr2: "MR2" };
/** What the last four axes of the k-space data count. */
const axes = [" coils", " k2", " k1", " k0"];

export function ResultView({
  algorithms,
  engine,
  input,
  onSettings,
  reconstruction,
  progress,
  raw,
  onRaw,
  onCancel,
}: Props) {
  const { name, params, status, result, error } = reconstruction;
  const measurement = input && "id" in input ? input : undefined;
  const showRaw = raw && !!measurement;
  const showImage = !showRaw && !!result;

  const algorithmInfo = algorithms.find((alg) => alg.id === params.algorithm);
  const paramRows = describeParams(params, algorithms);
  const failure =
    status === "failed"
      ? { title: "Reconstruction failed", text: error }
      : input && "error" in input
        ? { title: "Could not read the file", text: input.error }
        : undefined;

  const renderHeader = (controls?: ReactNode) => (
    <header className="job-header shrink-0 min-h-11 px-3 py-1 border-b flex flex-wrap items-center gap-x-2 gap-y-1 bg-[var(--color-background)] text-xs text-[var(--color-muted-foreground)]">
      <div className="job-meta flex items-center min-w-0 gap-2">
        <button type="button" aria-label="Open settings" className="settings-toggle" onClick={onSettings}>
          <SlidersHorizontal size={19} />
        </button>
        <h2 className="text-sm font-medium truncate min-w-0 text-[var(--color-foreground)]" title={name}>
          {name}
        </h2>
        {status !== "idle" && (
          <Tooltip>
            <TooltipTrigger asChild>
              <span
                tabIndex={0}
                className="shrink-0 max-w-[45%] truncate cursor-help hover:text-[var(--color-foreground)]"
              >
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
        )}
        {result && (
          <span className="shrink-0 tabular-nums" title="Duration of the reconstruction">
            {result.seconds.toFixed(1)} s
          </span>
        )}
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
        <span
          className="job-device shrink-0"
          title="What the worker runs on. The device setting takes effect with the next reconstruction."
        >
          {engine}
        </span>
        {result && reconstruction.files && (
          <ExportMenu key={result.id} name={name + "_reconstruction"} files={reconstruction.files} />
        )}
      </div>
    </header>
  );

  const renderStatus = () => (
    <div className="flex-1 overflow-hidden relative">
      {status === "running" ? (
        <div className="h-full flex flex-col items-center justify-center text-[var(--color-muted-foreground)] gap-2">
          {progress?.iteration != null && progress.iterations ? (
            <progress
              aria-label="Reconstruction iterations"
              className="w-56 h-2 accent-primary"
              value={progress.iteration}
              max={progress.iterations}
            />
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
            <pre className="text-xs font-mono whitespace-pre-wrap break-all text-[var(--color-destructive)]">
              {failure.text}
            </pre>
          </div>
        </div>
      ) : (
        <div className="h-full flex flex-col items-center justify-center text-center text-[var(--color-muted-foreground)] p-6 gap-2">
          {measurement && (
            <p className="text-sm">
              {formats[measurement.format]} ·{" "}
              {measurement.shape.map((size, i) => `${size}${axes[i - measurement.shape.length + 4] ?? ""}`).join(" × ")}
            </p>
          )}
        </div>
      )}
    </div>
  );

  return (
    <div className="h-full flex flex-col @container/job" data-status={status} data-shape={result?.shape.join()}>
      <Suspense fallback={<p className="p-4">Loading viewer…</p>}>
        {result && (
          <Activity mode={showImage ? "visible" : "hidden"}>
            <VolumeViewer
              key={result.id}
              id={result.id}
              resultShape={result.shape}
              renderHeader={showImage ? renderHeader : () => null}
            />
          </Activity>
        )}
        {input && !showImage && !showRaw && renderHeader()}
        {showRaw && <KSpaceViewer key={measurement.id} jobId={measurement.id} renderHeader={renderHeader} />}
        {!showImage && !showRaw && renderStatus()}
      </Suspense>
    </div>
  );
}
