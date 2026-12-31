import { originals, sourceFor, saveSource, catalogFor, paramsFor, newMethod, removeMethod } from "@/algorithms/methods";
import { lazy, Suspense, useEffect, useState } from "react";
import { FormProvider, useForm, useWatch } from "react-hook-form";
import { call, listen, start } from "@/api/client";
import { MainLayout } from "@/components/layout/MainLayout";
import { ReconstructionForm, type FormValues } from "@/components/reconstruction/ReconstructionForm";
import { ResultView, type Reconstruction } from "@/components/reconstruction/ResultView";
import type { Backend, InputFiles, InputInfo, Progress, Requests } from "@/worker/protocol";

const Editor = lazy(() => import("./editor/Editor"));

// names the measurements and results for the queries of the viewers
let count = 0;

/** A value that belongs to the state named by `key` and is void once that changes. */
type Keyed<T> = (T & { key: string }) | undefined;

type Engine = Requests["init"][1];

const engineLabel = (device: unknown) =>
  device === "gpu" ? "MR2 · PyTorch · WebGPU" : "MR2 · PyTorch · Wasm CPU";

export function App() {
  const preferred: Backend = navigator.gpu ? "gpu" : "cpu";
  const [algorithms, setAlgorithms] = useState(() => catalogFor(preferred));
  const [editing, setEditing] = useState<{ id: string; source: string }>();
  const create = (source: string) =>
    setEditing(
      newMethod(
        source,
        algorithms.map((item) => item.name),
      ),
    );
  const form = useForm<FormValues>({ defaultValues: { params: algorithms[0].default_params } });
  const device = useWatch({ control: form.control, name: "params.device" }) as Backend;
  const trajectory = useWatch({ control: form.control, name: "params.trajectory_calculator" }) as string;
  const [selected, setSelected] = useState<InputFiles & { id: number }>();
  const needsSequence = trajectory === "pulseq" && !selected?.file.name.toLowerCase().endsWith(".mr2");
  const missingSequence = needsSequence && !selected?.pulseq;
  // the worker and its number: a canceled reconstruction ends with it, while normal runs reuse it
  const [worker, setWorker] = useState({ backend: preferred, count: 0 });
  const [started, setStarted] = useState<Keyed<Engine | { error: string }>>();
  const [loaded, setLoaded] = useState<Keyed<(InputInfo & { id: string }) | { error: string }>>();
  const [reconstructed, setReconstructed] = useState<Keyed<Reconstruction>>();
  const [progress, setProgress] = useState<Progress>();
  const [showViewer, setShowViewer] = useState(false);
  const [raw, setRaw] = useState(false);
  // the number of the worker that a reconstruction waits for, until the measurement is loaded in it
  const [queued, setQueued] = useState<number>();

  const engineKey = String(worker.count);
  const engine = started?.key === engineKey ? started : undefined;
  const inputKey = `${engineKey} ${selected?.id} ${trajectory}`;
  const input = engine && "error" in engine ? engine : loaded?.key === inputKey ? loaded : undefined;
  const reconstruction: Reconstruction =
    reconstructed?.key === inputKey
      ? reconstructed
      : { name: selected?.file.name ?? "MRapp", params: algorithms[0].default_params, status: "idle" };
  const running = reconstruction.status === "running";

  useEffect(() => listen(setProgress), []);

  useEffect(() => {
    if (started?.key === engineKey) return;
    let current = true;
    setProgress(undefined);
    async function boot() {
      if (!worker.count && worker.backend === "gpu") {
        const adapter = await navigator.gpu.requestAdapter().catch(() => null);
        if (!current) return;
        if (!adapter) {
          form.setValue("params.device", "cpu");
          setWorker({ backend: "cpu", count: 0 });
          return;
        }
      }
      return start(worker.backend);
    }
    boot().then(
      (reply) => current && reply && setStarted({ key: engineKey, ...reply }),
      (error: Error) => current && setStarted({ key: engineKey, error: error.message }),
    );
    return () => {
      current = false;
    };
  }, [worker, engineKey, started]);

  const engineReady = !!engine && "backend" in engine;
  useEffect(() => {
    if (!engineReady || !selected || missingSequence) return;
    let current = true;
    call("load", {
      file: selected.file,
      trajectory,
      noise: selected.noise,
      pulseq: needsSequence ? selected.pulseq : undefined,
    }).then(
      (info) => current && setLoaded({ ...info, key: inputKey, id: `input-${++count}` }),
      (error: Error) => current && setLoaded({ key: inputKey, error: error.message }),
    );
    return () => {
      current = false;
    };
  }, [engineReady, selected, trajectory, inputKey, missingSequence, needsSequence]);

  const run = form.handleSubmit(async ({ params }) => {
    setShowViewer(true);
    setRaw(false);
    setQueued(undefined);
    setProgress(undefined);
    if (!selected || missingSequence) return;
    const { file, noise, pulseq } = selected;
    const name = file.name.replace(/\.[^.]+$/, "") || "result";
    const state = { key: inputKey, name, params, files: { file, noise, pulseq: needsSequence ? pulseq : undefined } };
    setReconstructed({ ...state, status: "running" });
    try {
      const result = await call("run", { params, source: sourceFor(params.algorithm) });
      setReconstructed({ ...state, status: "finished", result: { ...result, id: `result-${++count}` } });
    } catch (error) {
      // a canceled reconstruction ended with its worker, which voids this state
      setReconstructed({ ...state, status: "failed", error: (error as Error).message });
    }
  });

  const restart = (backend: Backend) => setWorker({ backend, count: worker.count + 1 });
  const waiting = queued === worker.count && !input;
  const cancel = () => {
    setShowViewer(false);
    if (waiting) setQueued(undefined);
    else restart(worker.backend);
  };
  // the device setting takes effect with the next reconstruction, so that the result stays until then
  const failed = reconstruction.error ?? (input && "error" in input ? input.error : "");
  // A WebGPU-enabled PyTorch interpreter can also run CPU methods.
  // Replace the worker if its GPU device was lost.
  const stale =
    (device === "gpu" && worker.backend === "cpu") ||
    /WebGPU (error|device lost)|The GPU failed/i.test(failed) ||
    !!(engine && "error" in engine);
  useEffect(() => {
    if (queued !== worker.count || !input) return;
    setQueued(undefined);
    if ("id" in input) void run();
  });
  return (
    <FormProvider {...form}>
      <MainLayout
        viewer={
          reconstruction.status === "finished"
            ? "View result"
            : reconstruction.status !== "idle"
              ? "Status"
              : input && "id" in input
                ? "K-space"
                : undefined
        }
        showViewer={showViewer}
        onView={() => {
          setRaw(reconstruction.status === "idle");
          setShowViewer(true);
        }}
        sidebar={
          <ReconstructionForm
            algorithms={algorithms}
            onEdit={(id) => setEditing({ id, source: sourceFor(id) })}
            onNew={(id) => create(sourceFor(id))}
            startup={
              !engine
                ? (progress ?? { stage: "Starting Python" })
                : selected && !input && !missingSequence
                  ? { stage: "Reading measurement" }
                  : undefined
            }
            file={selected?.file ?? null}
            noise={selected?.noise}
            pulseq={selected?.pulseq}
            onAuxiliary={(kind, file) => {
              if (selected) setSelected({ ...selected, [kind]: file, id: ++count });
            }}
            loadError={input && "error" in input ? input.error : undefined}
            onFile={(file) => {
              setShowViewer(false);
              setRaw(false);
              setSelected({ file, id: ++count });
            }}
            ready={!!selected && !missingSequence && (stale || !input || "id" in input)}
            running={running || waiting}
            onCancel={cancel}
            onSubmit={() => {
              if (!selected || missingSequence || waiting || running) return;
              if (!stale && !input) return setQueued(worker.count);
              if (!stale) return void run();
              restart(device);
              setQueued(worker.count + 1);
            }}
          />
        }
      >
        <ResultView
          algorithms={algorithms}
          engine={
            engineReady
              ? engineLabel(reconstruction.status === "idle" ? device : reconstruction.params.device)
              : undefined
          }
          input={input}
          onSettings={() => setShowViewer(false)}
          reconstruction={reconstruction}
          progress={progress}
          raw={raw}
          onRaw={setRaw}
          onCancel={cancel}
        />
      </MainLayout>
      {editing && (
        <Suspense
          fallback={
            <p role="status" className="fixed inset-0 z-50 grid place-items-center bg-black/70 text-white">
              Loading editor…
            </p>
          }
        >
          <Editor
            key={editing.id}
            id={editing.id}
            original={originals[editing.id]}
            source={editing.source}
            title={algorithms.find((item) => item.id === editing.id)?.name}
            loading={!engine ? (progress?.stage ?? "Starting Python") : undefined}
            onNew={create}
            onDelete={() => {
              removeMethod(editing.id);
              setAlgorithms((items) => items.filter((item) => item.id !== editing.id));
              form.setValue("params", paramsFor(algorithms[0], form.getValues("params")));
              setEditing(undefined);
            }}
            onClose={() => setEditing(undefined)}
            onSave={async (source) => {
              if (engine && "error" in engine) throw Error(engine.error);
              const method = await call("describe", { key: editing.id, source });
              if (algorithms.some((item) => item.id !== editing.id && item.name === method.name)) {
                throw Error("Choose a different Python name. A method with that name already exists.");
              }
              saveSource(method, source);
              setAlgorithms((items) =>
                items.some((item) => item.id === method.id)
                  ? items.map((item) => (item.id === method.id ? method : item))
                  : [...items, method],
              );
              form.setValue("params", paramsFor(method, form.getValues("params")));
              setEditing(undefined);
            }}
          />
        </Suspense>
      )}
    </FormProvider>
  );
}
