/** Reconstruct a series and match the signal of each voxel to a dictionary of a signal model. */
import * as mr2 from "mr2";
import { denoising, postprocess } from "@/worker/postprocessing";
import { separateSliceStacks } from "@/worker/preprocessing";
import { algorithm, fields, type Algorithm, type ParamsOf } from "./algorithm";
import type { Grid, Params, SignalInfo, SignalModel } from "./schema";
import { common } from "./shared";

const { IData, ImageIdx } = mr2.data;
const { models } = mr2.operators;
type KData = mr2.data.KData;
type Tensor = mr2.Tensor;

const grid = (minimum: number, maximum: number, samples = 256, spacing: Grid["spacing"] = "logarithmic"): Grid => ({ minimum, maximum, samples, spacing });
const t1 = { key: "t1", title: "T1 (ms)", grid: grid(100, 4000), fit: true };

/** Signal models for dictionary matching. Parameter values use the displayed units. */
const signalModels: SignalInfo[] = [
  { model: "t2", label: "T2 decay", timing: "te", parameters: [{ key: "decay_constant", title: "T2 (ms)", grid: grid(5, 500), fit: true }] },
  { model: "t2star", label: "T2* decay", timing: "te", parameters: [{ key: "decay_constant", title: "T2* (ms)", grid: grid(5, 500), fit: true }] },
  { model: "inversion", label: "T1 inversion recovery", timing: "ti", parameters: [t1] },
  { model: "saturation", label: "T1 saturation recovery", timing: null, parameters: [t1] },
  {
    model: "molli", label: "T1 MOLLI", timing: "ti",
    parameters: [
      { ...t1, fixed: 1000 },
      {
        key: "c", title: "MOLLI c (unitless)", description: "Correction factor c = B/A − 1. The model uses T1* = T1/c.",
        grid: grid(0.8, 2, 40, "linear"), fixed: 1.5, fit: false,
      },
    ],
  },
];

/** The settings of a signal model as they are when it is selected. */
const signalDefaults = ({ model, parameters }: SignalInfo): SignalModel => ({
  model,
  ...Object.fromEntries(parameters.map(({ key, fit, grid, fixed }) => [key, fit ? grid! : fixed!])),
});

const gridFields = fields([
  { key: "minimum", group: "solver", type: "number", title: "Minimum", minimum: 1e-9 },
  { key: "maximum", group: "solver", type: "number", title: "Maximum", minimum: 1e-9 },
  { key: "samples", group: "solver", type: "integer", title: "Samples", minimum: 2, maximum: 8192 },
  { key: "spacing", group: "solver", type: "string", title: "Spacing", enum: ["linear", "logarithmic"] },
]);

/** The settings of the fit. */
const mapping = fields([
  {
    key: "matching", group: "solver", type: "string", title: "Matching", default: "magnitude", enum: ["magnitude", "complex"],
    description: "Magnitude uses absolute signals. Complex assumes stable phase across frames and uses one coil reference.",
  },
  {
    key: "series_dim", group: "solver", type: "integer", title: "Series axis", default: 0, minimum: 0,
    description: "Zero-based time axis before coils and spatial dimensions. Complete 2D stacks separate into frames and slices.",
  },
  {
    key: "times_ms", group: "solver", type: "string", title: "Acquisition times (ms)", default: "",
    description: "Comma-separated times in frame order. Leave blank for header TE or TI in contrast order. Enter saturation times explicitly.",
  },
]);
type Settings = Params & ParamsOf<typeof mapping> & ParamsOf<typeof denoising>;

/** Names of the maps of a result along its series axis. */
function mapLabels(signal: SignalModel): string[] {
  const info = signalModels.find(({ model }) => model === signal.model)!;
  const fitted = info.parameters.filter(({ key }) => typeof signal[key] === "object").map(({ title }) => title);
  return [...fitted, "Amplitude (a.u.)", "Relative residual (unitless)"];
}

/** The operator of each signal model for times in ms and the names of its parameters after the amplitude, in the order of `forward`. */
const operators: Record<string, { create: (times: number[]) => mr2.operators.Operator<Tensor[]>; order: string[] }> = {
  t2: { create: (times) => new models.MonoExponentialDecay(times), order: ["decay_constant"] },
  t2star: { create: (times) => new models.MonoExponentialDecay(times), order: ["decay_constant"] },
  inversion: { create: (times) => new models.InversionRecovery(times), order: ["t1"] },
  saturation: { create: (times) => new models.SaturationRecovery(times), order: ["t1"] },
  molli: { create: (times) => new models.MOLLI(times), order: ["c", "t1"] },
};

const gridsOf = (signal: SignalModel) => Object.entries(signal).filter(([, value]) => typeof value === "object") as [string, Grid][];

function checkedTimes(times: number[], fitted: number): number[] {
  if (times.some((time) => !Number.isFinite(time) || time < 0) || new Set(times).size <= fitted) {
    throw new Error(`Provide finite, nonnegative times with at least ${fitted + 1} distinct values`);
  }
  return times;
}

/** Comma-separated times in ms as seconds. */
function parseTimes(text: string, fitted: number): number[] {
  const values = text.split(",").map((time) => (time.trim() ? Number(time) : NaN));
  if (values.some(Number.isNaN)) throw new Error("Enter comma-separated acquisition times in ms, for example 10,20,40");
  return checkedTimes(values.map((time) => time / 1000), fitted);
}

function validate(params: Settings) {
  const signal = params.signal_model!;
  const grids = gridsOf(signal);
  if (!grids.length) throw new Error("Select at least one parameter to fit");
  if (grids.some(([, grid]) => !(grid.minimum > 0 && grid.minimum < grid.maximum))) throw new Error("Grid minimum must be positive and smaller than maximum");
  if (grids.reduce((entries, [, grid]) => entries * grid.samples, 1) > 65536) throw new Error("Reduce grid samples to at most 65536 parameter combinations");
  if (params.matching === "complex" && params.post_denoiser !== "none" && params.post_input_mode === "magnitude") throw new Error("Complex matching requires complex denoiser input");
}

/** Reject mixed series and return the contrast order if this is a contrast axis. */
async function seriesContrasts(kdata: KData, axis: number): Promise<number[] | undefined> {
  if (axis >= kdata.shape.length - 4 || kdata.shape[axis] < 2) throw new Error("Choose a series axis with at least two frames");
  const count = kdata.shape[axis];
  const dim = axis - kdata.shape.length;
  const varying: Record<string, number[]> = {};
  for (const [name, counter] of (await ImageIdx.fromAcqidx(kdata.header.acqInfo.idx)).items() as [string, Tensor][]) {
    if (counter.rank < -dim || counter.shape.at(dim) === 1) continue;
    const rows = await mr2.tidyAsync((own) => own(() => counter.moveaxis(dim, -1).reshape([-1, count])).data());
    if (rows.every((value, i) => value === rows[i - (i % count)])) continue;
    const first = Array.from(rows.subarray(0, count));
    if (name === "slice" || new Set(first).size !== count || rows.some((value, i) => value !== first[i % count])) throw new Error("Series axis mixes slices or inconsistent frame indices");
    varying[name] = first;
  }
  if (Object.keys(varying).length > 1) throw new Error("Multiple acquisition counters vary along the series axis");
  return varying.contrast;
}

/** Acquisition times in seconds: those entered, or those of the header for a complete, ordered contrast series. */
async function acquisitionTimes(kdata: KData, params: Settings): Promise<number[]> {
  const axis = params.series_dim;
  const contrast = await seriesContrasts(kdata, axis);
  const count = kdata.shape[axis];
  const fitted = gridsOf(params.signal_model!).length;
  let times: number[];
  if (params.times_ms.trim()) times = parseTimes(params.times_ms, fitted);
  else {
    const timing = signalModels.find(({ model }) => model === params.signal_model!.model)!.timing;
    if (timing === null) throw new Error("Enter saturation times in frame order (ms)");
    if (!contrast?.every((value, i) => value === i)) throw new Error("Enter acquisition times in frame order. Header timing requires ordered contrast indices starting at zero.");
    const values = kdata.header[timing];
    times = checkedTimes(Array.from(Array.isArray(values) ? values : await values.data()), fitted);
  }
  if (times.length !== count) throw new Error(`Provide ${count} acquisition times in frame order (ms)`);
  return times;
}

/** Fitted parameters in declaration order, amplitude and relative residual of `signals (time, ...)`, stacked along a new first dimension. */
async function matchSignals(signals: Tensor, times: number[], params: Settings): Promise<Tensor> {
  const signal = params.signal_model!;
  const magnitude = params.matching === "magnitude";
  // all relaxation times and model delays use the same unit (ms)
  const { create, order } = operators[signal.model];
  const model = create(times.map((time) => time * 1000));
  const grids = gridsOf(signal);
  const simulate = (amplitude: Tensor, ...values: Tensor[]): Tensor => {
    const fitted = Object.fromEntries(grids.map(([key], i) => [key, values[i]]));
    const curve = model.forward(amplitude, ...order.map((key) => fitted[key] ?? mr2.tensor(signal[key] as number))) as Tensor;
    return magnitude ? curve.abs() : curve;
  };
  const axes = grids.map(([, { minimum, maximum, samples, spacing }]) => {
    const log = spacing === "logarithmic";
    const values = mr2.linspace(log ? Math.log(minimum) : minimum, log ? Math.log(maximum) : maximum, samples);
    return log ? values.exp() : values;
  });
  const matcher = new mr2.operators.DictionaryMatchOp(simulate, { indexOfScalingParameter: 0 });
  await matcher.append(mr2.tensor(1), ...mr2.meshgrid(...axes));
  return mr2.tidy(() => {
    const batch = magnitude ? signals.flatten(1).abs() : signals.flatten(1);
    const [amplitude, ...fitted] = matcher.forward(batch);
    const norm = batch.norm(0);
    const residual = batch.sub(simulate(amplitude, ...fitted)).norm(0).div(norm.clamp(1e-38));
    const values = mr2.stack([...fitted.map((value) => value.real()), amplitude.abs(), residual]);
    return mr2.where(norm.eq(0), 0, values).reshape([grids.length + 2, ...signals.shape.slice(1)]);
  });
}

/** Mapping on the images of one of the methods `solvers`, whose settings it shows with its own. */
export const quantitative = (solvers: Algorithm[]) => {
  // regularization keeps the noise of the later, darker images out of the fit
  const initial = solvers.find(({ id }) => id === "tv")!;
  return algorithm({
    id: "quantitative",
    name: "Quantitative mapping",
    description: "Reconstruct a series and fit T1, T2 or T2* by dictionary matching.",
    fields: [
      ...denoising,
      ...common,
      {
        key: "reconstruction", group: "solver", type: "string", title: "Image reconstruction", default: initial.id,
        enum: solvers.map(({ id }) => id),
      },
      ...mapping,
    ],
    signal_models: signalModels,
    grid_fields: gridFields,
    // mapping starts with the settings of the default image reconstruction and the first signal model
    defaults: { ...Object.fromEntries(initial.fields.map((field) => [field.key, field.default])), signal_model: signalDefaults(signalModels[0]) },
    maps: (params) => ({ axis: params.series_dim as number, labels: mapLabels(params.signal_model!) }),
    async run(kdata, params, context) {
      const solver = solvers.find(({ id }) => id === params.reconstruction);
      if (!solver) throw new Error(`Unknown image reconstruction ${params.reconstruction}`);
      validate(params);
      kdata = await separateSliceStacks(kdata);
      if (context.calibration) context = { ...context, calibration: await separateSliceStacks(context.calibration) };
      const axis = params.series_dim;
      const times = await acquisitionTimes(kdata, params);
      const complexFit = params.matching === "complex";
      if (complexFit && params.csm_algorithm === "none" && kdata.shape.at(-4)! > 1) throw new Error("Complex matching requires coil combination or a single coil");
      // a common sensitivity map preserves the sign and phase between frames; avoid estimating it at a signal null
      let frame = 0;
      if (complexFit && params.csm_algorithm !== "none") {
        const others = kdata.data.shape.map((_, i) => i).filter((i) => i !== axis);
        frame = await mr2.item(() => kdata.data.abs().square().sum(others).argmax(0));
      }
      const index: mr2.Index[] = [...Array(axis).fill(null), [frame, frame + 1]];
      if (complexFit) context = { ...context, csmReference: index };
      const image = await postprocess(await solver.run(kdata, params, context), params, context);
      // the position can distinguish slices even when the slice counter is absent
      const dim = axis - image.shape.length;
      const varies = (value: Tensor, dim: number, tolerance: number) => mr2.item(() => value.sub(value.narrow(dim, 0, 1)).abs().gt(tolerance).any());
      for (const coordinate of image.header.position.zyx) {
        if (coordinate.rank >= -dim && (await varies(coordinate, dim, 1e-6))) throw new Error("Series frames have different image positions");
      }
      const rotation = image.header.orientation.asMatrix();
      if (rotation.rank >= 2 - dim && (await varies(rotation, dim - 2, 1e-4))) throw new Error("Series frames have different image orientations");
      context.progress("Matching dictionary");
      const signals = complexFit ? image.data.expand(image.shape) : image.data.expand(image.shape).norm(-4, true);
      const maps = await matchSignals(signals.moveaxis(axis, 0), times, params);
      const header = image.index(...index).header;
      header.te = header.ti = [];
      return new IData(maps.moveaxis(0, axis), header);
    },
  });
};
