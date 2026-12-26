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
      key: "iterations", group: "solver", type: "integer", title: "Iterations", default: 75, minimum: 1,
      description: "Number of Adam steps.",
    },
    {
      key: "learning_rate", group: "solver", type: "number", title: "Learning rate", default: 0.2, minimum: 1e-9,
      description: "Adam step size for normalized intensities, centers and log widths.",
    },
    {
      key: "analytic", group: "solver", type: "boolean", title: "Analytic encoding", default: false,
      description: "Evaluate the Fourier transform of the blobs at the sample positions instead of rendering an image first.",
    },
  ],
  async run(kdata, params, context) {
    const { DirectReconstruction, GaussianSplatReconstruction } = mr2.algorithms.reconstruction;
    const dcf = await densityWeights(kdata, params);
    const method = await coilSensitivities(params.csm_algorithm, kdata, context);
    const maps = typeof method === "function" ? await method(await (await DirectReconstruction.create({ kdata, dcf, csm: null })).forward(kdata)) : method;
    const recon = await GaussianSplatReconstruction.create({
      kdata,
      dcf,
      // with maps a single image is fitted. The analytic encoding fits each coil and combines the images with the maps
      csm: params.analytic && maps ? () => Promise.resolve(maps) : maps,
      analytic: params.analytic,
      nGaussians: Math.min(params.gaussians, kdata.header.reconMatrix.zyx.reduce((a, b) => a * b)),
      maxIterations: params.iterations,
      learningRate: params.learning_rate,
      initialWidth: 0.5,
      seed: 0,
      callback: iterations(context, "Adam", params.iterations),
    });
    return recon.forward(kdata);
  },
});
