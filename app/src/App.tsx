import { useEffect, useState } from "react";
import { FormProvider, useForm, useWatch } from "react-hook-form";
import { call, listen, start } from "@/api/client";
import { MainLayout } from "@/components/layout/MainLayout";
import { ReconstructionForm, type FormValues } from "@/components/reconstruction/ReconstructionForm";
import { ResultView, type Reconstruction } from "@/components/reconstruction/ResultView";
import type { Backend, InputInfo, Progress, Requests } from "@/worker/protocol";

// names the measurements and results for the queries of the viewers
let count = 0;

function closeSettings() {
  const settings = document.getElementById("jobs");
  if (settings?.matches(":popover-open")) settings.hidePopover();
}

/** A value that belongs to the state named by `key` and is void once that changes. */
type Keyed<T> = (T & { key: string }) | undefined;

type Engine = Requests["init"][1];

/** What the reconstruction runs on, with a note if the CPU backend has no threads. */
const engineLabel = ({ backend, threads }: Engine) =>
  backend === "gpu" ? "WebGPU" : threads ? `CPU, ${threads} threads` : "CPU, one thread (the page is not cross-origin isolated)";

function Workspace({ engine: first }: { engine: Engine }) {
  const { algorithms } = first;
  const form = useForm<FormValues>({ defaultValues: { name: "", params: algorithms[0].default_params } });
  const device = useWatch({ control: form.control, name: "params.device" }) as Backend;
  const trajectory = useWatch({ control: form.control, name: "params.trajectory_calculator" }) as string;
  const [selected, setSelected] = useState<{ file: File; id: number }>();
  // the worker and its number: a canceled reconstruction ends with it, and a run on another device starts with a new one
  const [worker, setWorker] = useState({ backend: first.backend, count: 0 });
  const [started, setStarted] = useState<Keyed<{ label: string } | { error: string }>>({ key: "0", label: engineLabel(first) });
  const [loaded, setLoaded] = useState<Keyed<(InputInfo & { id: string }) | { error: string }>>();
  const [reconstructed, setReconstructed] = useState<Keyed<Reconstruction>>();
  const [progress, setProgress] = useState<Progress>();
  const [raw, setRaw] = useState(false);
  // the number of the worker that a reconstruction waits for, until the measurement is loaded in it
  const [queued, setQueued] = useState<number>();

  const engineKey = String(worker.count);
  const engine = started?.key === engineKey ? started : undefined;
  const inputKey = `${engineKey} ${selected?.id} ${trajectory}`;
  const input = engine && "error" in engine ? engine : loaded?.key === inputKey ? loaded : undefined;
  const reconstruction: Reconstruction =
    reconstructed?.key === inputKey ? reconstructed : { name: selected?.file.name ?? "MRapp", params: algorithms[0].default_params, status: "idle" };
  const running = reconstruction.status === "running";

  useEffect(() => listen(setProgress), []);

  useEffect(() => {
    // the first worker already runs
    if (started?.key === engineKey) return;
    let current = true;
    start(worker.backend).then(
      (reply) => current && setStarted({ key: engineKey, label: engineLabel(reply) }),
      (error: Error) => current && setStarted({ key: engineKey, error: error.message }),
    );
    return () => {
      current = false;
    };
  }, [worker, engineKey, started]);

  const engineReady = !!engine && "label" in engine;
  useEffect(() => {
    if (!engineReady || !selected) return;
    let current = true;
    call("load", { file: selected.file, trajectory }).then(
      (info) => current && setLoaded({ ...info, key: inputKey, id: `input-${++count}` }),
      (error: Error) => current && setLoaded({ key: inputKey, error: error.message }),
    );
    return () => {
      current = false;
    };
  }, [engineReady, selected, trajectory, inputKey]);

  const run = form.handleSubmit(async ({ name, params, noise, networks = {} }) => {
    closeSettings();
    setRaw(false);
    setQueued(undefined);
    setProgress(undefined);
    const state = { key: inputKey, name: name || selected!.file.name, params };
    setReconstructed({ ...state, status: "running" });
    try {
      const files = Object.fromEntries(Object.entries(networks).map(([key, list]) => [key, list[0]]));
      const result = await call("run", { params, noise: noise?.[0], files });
      setReconstructed({ ...state, status: "finished", result: { ...result, id: `result-${++count}` } });
    } catch (error) {
      // a canceled reconstruction ended with its worker, which voids this state
      setReconstructed({ ...state, status: "failed", error: (error as Error).message });
    }
  });

  const restart = (backend: Backend) => setWorker({ backend, count: worker.count + 1 });
  const cancel = () => restart(worker.backend);
  // the device setting takes effect with the next reconstruction, so that the result stays until then
  const failed = reconstruction.error ?? (input && "error" in input ? input.error : "");
  // a GPU that failed may be lost for the worker, so the next reconstruction starts another one
  const stale = device !== worker.backend || failed.startsWith("The GPU failed");
  useEffect(() => {
    if (queued === worker.count && input && "id" in input) void run();
  });
  return (
    <FormProvider {...form}>
      <MainLayout
        sidebar={
          <ReconstructionForm
            algorithms={algorithms}
            file={selected?.file ?? null}
            onFile={(file) => setSelected({ file, id: ++count })}
            ready={!!selected && !running && (stale || (!!input && "id" in input))}
            running={running}
            onCancel={cancel}
            onSubmit={() => {
              if (!stale) return void run();
              restart(device);
              setQueued(worker.count + 1);
            }}
          />
        }
      >
        <ResultView
          algorithms={algorithms}
          engine={engine && "label" in engine ? engine.label : undefined}
          input={input}
          hasFile={!!selected}
          reconstruction={reconstruction}
          progress={progress}
          raw={raw}
          onRaw={setRaw}
          onCancel={cancel}
        />
      </MainLayout>
    </FormProvider>
  );
}

/** Starts the first worker, which tells the methods there are and the backend it chose. */
export function App() {
  const [engine, setEngine] = useState<Engine | { error: string }>();
  useEffect(() => {
    let current = true;
    start().then(
      (reply) => current && setEngine(reply),
      (error: Error) => current && setEngine({ error: error.message }),
    );
    return () => {
      current = false;
    };
  }, []);
  if (!engine) return null;
  if ("error" in engine) return <p className="p-6 text-sm text-[var(--color-destructive)]">MRapp could not start: {engine.error}</p>;
  return <Workspace engine={engine} />;
}
