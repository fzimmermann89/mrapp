import * as mr2 from "mr2";
import { algorithm } from "./algorithm";
import { coilSensitivities, imageFields } from "./shared";

export const grappa = algorithm({
  id: "grappa",
  name: "GRAPPA",
  description: "Fills missing Cartesian samples using fully sampled central calibration data.",
  fields: [
    ...imageFields,
    {
      key: "kernel_radius", group: "solver", type: "integer", title: "Kernel radius", default: 2, minimum: 1, maximum: 4,
      description: "A radius of 2 uses 5 samples per axis.",
    },
    {
      key: "regularization", group: "solver", type: "number", title: "Regularization", default: 0.01, minimum: 0,
      description: "Increase to stabilize the GRAPPA kernel fit when calibration data are noisy.",
    },
  ],
  async run(kdata, params, context) {
    const width = 2 * params.kernel_radius + 1;
    const acs = await (context.calibration ?? kdata).acs();
    const recon = await mr2.algorithms.reconstruction.GrappaReconstruction.create(kdata, acs, [kdata.header.encodingMatrix.z === 1 ? 1 : width, width, width], {
      regularization: params.regularization,
      csm: await coilSensitivities(params.csm_algorithm, kdata, context),
    });
    return recon.forward(kdata);
  },
});
