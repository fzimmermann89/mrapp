import * as mr2 from "mr2";
import { load } from "@/networks";
import { onImages, plain } from "@/networks/network";
import { imageScale, noiseLevel } from "@/worker/preprocessing";
import { algorithm } from "./algorithm";
import { OWN_FILE } from "./schema";
import { cgSolve, coilSensitivities, imageFields, startImage } from "./shared";

/** A network of the user has no trained iterations and weights. */
const own = { network: [OWN_FILE] };

export const modl = algorithm({
  id: "modl",
  name: "MoDL",
  description: "Unrolled reconstruction that alternates a network with conjugate gradient data consistency.",
  fields: [
    ...imageFields,
    {
      key: "network", group: "solver", type: "network", role: "modl", title: "Network",
      description: "A built-in network comes with the number of iterations and their regularization weights.",
    },
    {
      key: "iterations", group: "solver", type: "integer", title: "Iterations", default: 5, minimum: 1, visible_when: own,
      description: "Number of unrolled iterations. The network and its weight are shared between them.",
    },
    {
      key: "regularization", group: "solver", type: "number", title: "Regularization", default: 0.5, minimum: 1e-9, visible_when: own,
      description: "Weight of the network output in each data consistency solve.",
    },
    ...cgSolve,
  ],
  async run(kdata, params, context) {
    const { network, model, settings } = await load("modl", "network", params, context);
    const weights = network?.weights ?? Array<number>(params.iterations).fill(params.regularization);
    const recon = await mr2.algorithms.reconstruction.ModlReconstruction.create({
      kdata,
      csm: await coilSensitivities(params.csm_algorithm, kdata, context),
      network: (image) => image,
      regularizationWeight: [...weights],
      initialIterations: network?.initialIterations,
      cgMaxIterations: params.cg_iterations,
      cgTolerance: params.cg_tolerance,
    });
    const start = await startImage(recon, kdata);
    // the standard deviation of fully sampled k-space data of an image is the root mean square of its coil images
    const scale = network
      ? Math.max(await mr2.item(() => (recon.csmOp?.forward(start) ?? start).abs().square().mean().sqrt()), (await noiseLevel(start)) / network.maximumNoise)
      : await imageScale(start);
    start.dispose();
    const apply = onImages(network ? network.build(model, settings) : plain(model), scale);
    let iteration = 0;
    recon.network = [
      (image) => {
        context.progress("MoDL", ++iteration, weights.length);
        return apply(image);
      },
    ];
    return recon.forward(kdata);
  },
});
