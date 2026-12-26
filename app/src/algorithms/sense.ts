import * as mr2 from "mr2";
import { noiseLevel } from "@/worker/preprocessing";
import { algorithm } from "./algorithm";
import { acquisition, coilSensitivities, densityCompensation, densityWeights, imageFields } from "./shared";

export const sense = algorithm({
  id: "sense",
  name: "Iterative SENSE",
  description: "Uses Tikhonov regularization to control noise amplification.",
  fields: [
    ...imageFields,
    ...densityCompensation,
    {
      key: "regularization", group: "solver", type: "number", title: "Regularization", default: 10, minimum: 0,
      description: "Weight relative to the ratio of noise to signal variance in the data. Higher values suppress noise but can leave fold-over. Zero disables Tikhonov regularization.",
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
    });
    const image = (await recon.directReconstruction(kdata)).data;
    const unweighted = mr2.tidy(() => acquisition(recon).adjoint(kdata.data));
    // density weights change the noise of the image by the inverse of what the sampling density does to that of the adjoint
    const noise = 2 * (await noiseLevel(image)) * (await noiseLevel(unweighted));
    recon.regularizationWeight = mr2.tensor((params.regularization * noise) / (await mr2.item(() => image.abs().square().mean())));
    image.dispose();
    unweighted.dispose();
    return recon.forward(kdata);
  },
});
