import * as mr2 from "mr2";
import { algorithm } from "./algorithm";
import { coilSensitivities, densityCompensation, densityWeights, imageFields, iterations } from "./shared";

export const gaussianSplat = algorithm({
  id: "gaussian_splat",
  name: "Gaussian splat",
  description: "Fits the image as a sum of Gaussian blobs to the measured data.",
  fields: [
    ...imageFields,
    ...densityCompensation,
    {
      key: "gaussians", group: "solver", type: "integer", title: "Gaussians", default: 4000, minimum: 1,
      description: "Number of blobs per image or volume, at most one per voxel. More blobs show finer detail and take longer.",
    },
    {
      key: "iterations", group: "solver", type: "integer", title: "Iterations", default: 150, minimum: 1,
      description: "Number of Adam steps.",
    },
    {
      key: "learning_rate", group: "solver", type: "number", title: "Learning rate", default: 0.1, minimum: 1e-9,
      description: "Adam step size for normalized intensities, centers and log widths.",
    },
    {
      key: "analytic", group: "solver", type: "boolean", title: "Analytic encoding", default: false,
      description: "Evaluate the Fourier transform of the blobs at the sample positions instead of rendering an image first.",
    },
  ],
  async run(kdata, params, context) {
    const recon = await mr2.algorithms.reconstruction.GaussianSplatReconstruction.create({
      kdata,
      dcf: await densityWeights(kdata, params),
      csm: await coilSensitivities(params.csm_algorithm, kdata, context),
      analytic: params.analytic,
      nGaussians: Math.min(params.gaussians, kdata.header.reconMatrix.zyx.reduce((a, b) => a * b)),
      maxIterations: params.iterations,
      learningRate: params.learning_rate,
      seed: 0,
      callback: iterations(context, "Adam", params.iterations),
    });
    return recon.forward(kdata);
  },
});
