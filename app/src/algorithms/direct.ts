import * as mr2 from "mr2";
import { algorithm } from "./algorithm";
import { coilSensitivities, densityCompensation, densityWeights, imageFields } from "./shared";

export const direct = algorithm({
  id: "direct_reconstruction",
  name: "Direct reconstruction",
  description: "Uses the adjoint Fourier transform with optional coil combination.",
  fields: [...imageFields, ...densityCompensation],
  async run(kdata, params, context) {
    const recon = await mr2.algorithms.reconstruction.DirectReconstruction.create({ kdata, dcf: await densityWeights(kdata, params), csm: await coilSensitivities(params.csm_algorithm, kdata, context) });
    return recon.forward(kdata);
  },
});
