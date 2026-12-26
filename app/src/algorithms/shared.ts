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
    key: "csm_algorithm", group: "preprocessing", type: "string", title: "Coil sensitivity maps", default: "auto",
    enum: ["auto", "walsh", "inati", "espirit", "none"], labels: { auto: "Automatic", espirit: "ESPIRiT" },
    description: "Automatic is Walsh's method on the fully sampled center of k-space if lines are missing. Walsh and Inati use coil images of all data, which are folded then. ESPIRiT needs a sampled center. None keeps coils separate.",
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

/**
 * The maps with the phase of their principal coil combination removed instead of that of the first coil, which jumps
 * where the first coil has no signal: a denoiser of the complex image draws a dark line there.
 */
function alignPhase({ data, header }: mr2.data.CsmData): mr2.data.CsmData {
  return mr2.tidy(() => {
    const coils = data.moveaxis(-4, -1).flatten(-4, -2);
    const principal = mr2.eigh(coils.adjoint().matmul(coils))[1].narrow(-1, data.shape.at(-4)! - 1, 1);
    const reference = coils.matmul(principal).reshape([...data.shape.slice(0, -4), 1, ...data.shape.slice(-3)]);
    return new CsmData(data.mul(reference.conj().sgn()), header);
  });
}

/** Distance from the center of k-space to the nearest Cartesian line that is missing in any image, infinite if there is none or for other trajectories. */
async function missingLineDistance({ header, traj }: KData): Promise<number> {
  if (!(await traj.typeAlongKzyx()).every((type) => type & mr2.data.TrajType.ONGRID)) return Infinity;
  const { y, z } = header.encodingMatrix;
  const [centerY, centerZ] = [y >> 1, z >> 1];
  const position = mr2.tidy(() => traj.kz.round().add(centerZ).mul(y).add(traj.ky.round().add(centerY)));
  const lines = await position.data();
  const linesPerImage = position.shape.slice(-4).reduce((a, b) => a * b);
  position.dispose();
  const sampled = new Uint8Array((lines.length / linesPerImage) * z * y);
  lines.forEach((line, i) => (sampled[Math.floor(i / linesPerImage) * z * y + line] = 1));
  return sampled.reduce((nearest, isSampled, i) => (isSampled ? nearest : Math.min(nearest, Math.max(Math.abs((i % y) - centerY), Math.abs((Math.floor(i / y) % z) - centerZ)))), Infinity);
}

/** Estimate coil maps per image, or share those of a reference frame across a series. */
export async function coilSensitivities(method: string, kdata: KData, { calibration, csmReference }: Context): Promise<mr2.algorithms.reconstruction.CsmCalculation | mr2.data.CsmData | null> {
  if (method === "none") return null;
  if (method === "auto" || method === "espirit") {
    let lines = calibration ?? kdata;
    if (csmReference) {
      // a separate calibration may already be shared across the series
      const dim = csmReference.length - 1 - kdata.shape.length;
      if (lines.shape.slice(0, -4).join() === kdata.shape.slice(0, -4).join()) lines = lines.index(...csmReference);
      else if (lines.shape.length >= -dim && lines.shape.at(dim) !== 1) throw new Error("Coil calibration must share one reference across frames");
    }
    if (method === "espirit") return alignPhase(await CsmData.fromKDataEspirit(lines));
    const distance = await missingLineDistance(lines);
    // the images below are not folded without missing lines, and without a fully sampled center there is nothing better
    if (distance > 2 && (calibration || distance < Infinity)) {
      // the window is zero from the nearest missing line on
      const width = new mr2.data.SpatialDimension(2 * distance, 2 * distance, lines.header.encodingMatrix.x);
      const recon = await mr2.algorithms.reconstruction.DirectReconstruction.create({ kdata: lines, csm: null });
      return mr2.tidyAsync(async (own) => CsmData.fromIDataWalsh(own(await recon.forward(distance < Infinity ? own(() => lines.apodize({ width })) : lines))));
    }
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
