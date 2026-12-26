import * as mr2 from "mr2";
import { algorithm } from "./algorithm";
import { coilSensitivities, densityCompensation, densityWeights, imageFields } from "./shared";

export const sense = algorithm({
  id: "sense",
  name: "Iterative SENSE",
  description: "Uses Tikhonov regularization to control noise amplification.",
  fields: [
    ...imageFields,
    ...densityCompensation,
    {
      key: "regularization", group: "solver", type: "number", title: "Regularization (λ)", default: 0.01, minimum: 0,
      description: "Higher values suppress noise but can reduce fine detail. Zero disables Tikhonov regularization.",
    },
    {
      key: "iterations", group: "solver", type: "integer", title: "Iterations", default: 10, minimum: 1,
      description: "Maximum number of solver steps. More steps can improve convergence but take longer.",
    },
  ],
  async run(kdata, params, context) {
    const recon = await mr2.algorithms.reconstruction.RegularizedIterativeSENSEReconstruction.create({
      kdata,
      dcf: await densityWeights(kdata, params),
      csm: await coilSensitivities(params.csm_algorithm, kdata, context),
      nIterations: params.iterations,
      regularizationWeight: params.regularization,
    });
    return recon.forward(kdata);
  },
});
