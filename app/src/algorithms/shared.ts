/** Settings and steps that several reconstruction methods share. */
import * as mr2 from "mr2";
import { denoising, equalization } from "@/worker/postprocessing";
import { noiseLevel, preprocessingFields } from "@/worker/preprocessing";
import { fields, type Context, type ParamsOf } from "./algorithm";

const { CsmData, DcfData } = mr2.data;
type KData = mr2.data.KData;

/** The settings before the reconstruction, which every method has. */
export const common = fields([
  ...preprocessingFields,
  {
    key: "csm_algorithm", group: "preprocessing", type: "string", title: "Coil sensitivity maps", default: "espirit",
    enum: ["walsh", "inati", "espirit", "none"], labels: { espirit: "ESPIRiT" },
    description: "ESPIRiT uses central k-space. Walsh and Inati estimate maps from coil images, which are folded if lines are missing. None keeps coils separate.",
  },
]);

/** The settings that every method that reconstructs images has. */
export const imageFields = fields([...denoising, ...common, ...equalization]);

export const densityCompensation = fields([
  {
    key: "dcf", group: "preprocessing", type: "string", title: "Density compensation", default: "voronoi",
    enum: ["voronoi", "pipe"], labels: { pipe: "Pipe–Menon" },
    description: "Weight samples by local spacing with Voronoi or estimate weights iteratively with Pipe–Menon.",
  },
  {
    key: "dcf_iterations", group: "preprocessing", type: "integer", title: "Pipe–Menon iterations", default: 10, minimum: 1,
    visible_when: { dcf: ["pipe"] },
    description: "More iterations refine density weights and increase preprocessing time.",
  },
]);

/** The settings of the reconstructions that PDHG solves, starting from a few CG steps, with the default `regularization`. */
export const regularized = (regularization: number) => fields([
  {
    key: "cg_tolerance", group: "solver", type: "number", title: "CG initialization tolerance", default: 1e-6, minimum: 0, maximum: 1,
    description: "Stop the initial CG solve when the relative residual falls below this value. Zero disables early stopping.",
  },
  {
    key: "regularization", group: "solver", type: "number", title: "Regularization", default: regularization, minimum: 0,
    description: "Weight relative to the noise measured in the image. Higher values smooth more, lower values preserve more fine detail.",
  },
  {
    key: "iterations", group: "solver", type: "integer", title: "Iterations", default: 60, minimum: 1,
    description: "Number of PDHG updates. Increase if the reconstruction has not converged.",
  },
]);

/** The settings of a data consistency solve. */
export const cgSolve = fields([
  {
    key: "cg_iterations", group: "solver", type: "integer", title: "CG iterations", default: 30, minimum: 1,
    description: "Maximum steps in each data consistency solve.",
  },
  {
    key: "cg_tolerance", group: "solver", type: "number", title: "CG tolerance", default: 1e-6, minimum: 0, maximum: 1,
    description: "Residual tolerance for each CG solve.",
  },
]);

/** Reports the iterations of an optimizer. */
export const iterations = (context: Context, stage: string, total: number) => (status: { iterationNumber: number }) => context.progress(stage, status.iterationNumber + 1, total);

/** Estimate coil maps per image, or share those of a reference frame across a series. */
export async function coilSensitivities(method: string, kdata: KData, { calibration, csmReference }: Context): Promise<mr2.algorithms.reconstruction.CsmCalculation | mr2.data.CsmData | null> {
  if (method === "none") return null;
  if (method === "espirit") {
    let lines = calibration ?? kdata;
    if (csmReference) {
      // a separate calibration may already be shared across the series
      const dim = csmReference.length - 1 - kdata.shape.length;
      if (lines.shape.slice(0, -4).join() === kdata.shape.slice(0, -4).join()) lines = lines.index(...csmReference);
      else if (lines.shape.length >= -dim && lines.shape.at(dim) !== 1) throw new Error("ESPIRiT calibration must share one reference across frames");
    }
    return CsmData.fromKDataEspirit(lines);
  }
  const estimate = method === "inati" ? CsmData.fromIDataInati.bind(CsmData) : CsmData.fromIDataWalsh.bind(CsmData);
  return (image) => estimate(csmReference ? image.index(...csmReference) : image);
}

export const densityWeights = (kdata: KData, params: ParamsOf<typeof densityCompensation>) =>
  params.dcf === "pipe" ? DcfData.fromTrajPipe(kdata.traj, kdata.header.encodingMatrix, { nIterations: params.dcf_iterations }) : DcfData.fromTrajVoronoi(kdata.traj);

/** The acquisition operator of a reconstruction, with coil combination if it has sensitivity maps. */
export const acquisition = ({ fourierOp, csmOp }: mr2.algorithms.reconstruction.Reconstruction): mr2.operators.LinearOperator => (csmOp ? fourierOp.compose(csmOp) : fourierOp);

/** Start of the regularized solvers: a few CG steps, the weight relative to the noise of the image and the spatial dimensions. */
export async function initialImage(kdata: KData, params: ParamsOf<typeof common> & ParamsOf<ReturnType<typeof regularized>>, context: Context) {
  const op = acquisition(await mr2.algorithms.reconstruction.DirectReconstruction.create({ kdata, csm: await coilSensitivities(params.csm_algorithm, kdata, context) }));
  const rhs = op.adjoint(kdata.data);
  // the library takes an absolute tolerance: scale it to the initial residual
  const tolerance = params.cg_tolerance * (await rhs.norm().item());
  const image = await mr2.algorithms.cg(op.gram, rhs, { maxIterations: 5, tolerance });
  const dims = image.shape.at(-3) === 1 ? [-2, -1] : [-3, -2, -1];
  return { op, image, weight: params.regularization * (await noiseLevel(image)), dims };
}

/**
 * The image of a few CG steps, which networks take their reference intensity from: the adjoint of undersampled data
 * that have no density compensation is darker than the image.
 */
export function startImage(recon: mr2.algorithms.reconstruction.Reconstruction, kdata: KData): Promise<mr2.Tensor> {
  const op = acquisition(recon);
  return mr2.algorithms.cg(op.gram, op.adjoint(kdata.data), { maxIterations: 5 });
}
