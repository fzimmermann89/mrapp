import * as mr2 from "mr2";
import { denoiser } from "@/networks";
import { imageScale } from "@/worker/preprocessing";
import { algorithm } from "./algorithm";
import { cgSolve, coilSensitivities, imageFields, iterations, startImage } from "./shared";

export const pnp = algorithm({
  id: "pnp_admm",
  name: "PnP-ADMM",
  description: "Alternates data consistency with denoising of each complex image plane by a network.",
  fields: [
    ...imageFields,
    {
      key: "denoiser", group: "solver", type: "network", role: "denoiser", title: "Denoiser",
      description: "Apply this denoiser to the complex image at every ADMM step.",
    },
    {
      key: "iterations", group: "solver", type: "integer", title: "ADMM iterations", default: 3, minimum: 1,
      description: "Each iteration denoises the image and fits it back to the measured data.",
    },
    {
      key: "rho", group: "solver", type: "number", title: "ADMM penalty (ρ)", default: 0.1, minimum: 1e-9,
      description: "Higher values give more weight to the denoiser during the data fit.",
    },
    ...cgSolve,
  ],
  async run(kdata, params, context) {
    const recon = await mr2.algorithms.reconstruction.PlugAndPlayReconstruction.create({
      kdata,
      csm: await coilSensitivities(params.csm_algorithm, kdata, context),
      denoiser: (image) => image,
      tau: 1 / params.rho,
      maxIterations: params.iterations,
      cgMaxIterations: params.cg_iterations,
      cgTolerance: params.cg_tolerance,
      callback: iterations(context, "ADMM", params.iterations),
    });
    const start = await startImage(recon, kdata);
    const kind = { coilwise: kdata.shape.at(-4) === 1 || start.shape.at(-4)! > 1, magnitude: false };
    recon.denoiser = await denoiser("denoiser", params, context, kind, await imageScale(start));
    start.dispose();
    return recon.forward(kdata);
  },
});
