import * as mr2 from "mr2";
import { imageScale, separateSliceStacks } from "@/worker/preprocessing";
import { algorithm } from "./algorithm";
import { coilSensitivities, densityCompensation, densityWeights, imageFields, iterations } from "./shared";

const local = { mode: ["local"] };

export const lowRank = algorithm({
  id: "low_rank",
  name: "Low rank",
  description: "Reconstruct related frames, echoes or contrasts together, globally or in local patches.",
  fields: [
    ...imageFields,
    ...densityCompensation,
    {
      key: "mode", group: "solver", type: "string", title: "Mode", default: "global", enum: ["global", "local"],
      description: "Global shares structure across the full image. Local compares corresponding patches across frames.",
    },
    {
      key: "series_dim", group: "solver", type: "integer", title: "Series axis", default: 0, minimum: 0,
      description: "Zero-based axis of frames, echoes or contrasts before the coil and spatial axes. Slices stay independent.",
    },
    {
      key: "patch_size", group: "solver", type: "integer", title: "Local patch size", default: 8, minimum: 1, visible_when: local,
      description: "Side length in pixels for 2D patches or voxels for 3D patches. Only used in Local mode.",
    },
    {
      key: "stride", group: "solver", type: "integer", title: "Local patch stride", default: 0, minimum: 0, visible_when: local,
      description: "Zero uses disjoint patches. Smaller steps increase overlap and may require less regularization.",
    },
    {
      key: "regularization", group: "solver", type: "number", title: "Regularization", default: 0.02, minimum: 0,
      description: "Nuclear norm weight relative to the 99th percentile of the direct image magnitude. Retune when changing patch size or overlap.",
    },
    {
      key: "iterations", group: "solver", type: "integer", title: "Iterations", default: 60, minimum: 1,
      description: "Maximum number of PDHG iterations.",
    },
  ],
  async run(kdata, params, context) {
    kdata = await separateSliceStacks(kdata);
    const axis = params.series_dim;
    if (axis >= kdata.shape.length - 4 || kdata.shape[axis] < 2) throw new Error("Select a series axis with at least two frames, echoes or contrasts.");
    const slices = kdata.header.acqInfo.idx.slice;
    const dim = axis - kdata.shape.length;
    if (slices.rank >= -dim && (await mr2.item(() => slices.ne(slices.narrow(dim, 0, 1)).any()))) {
      throw new Error("The series axis mixes different slices. Select a frame, echo or contrast axis.");
    }
    const ndim = kdata.header.reconMatrix.z > 1 ? 3 : 2;
    const local = params.mode === "local";
    const recon = await mr2.algorithms.reconstruction.LowRankReconstruction.create({
      kdata,
      csm: await coilSensitivities(params.csm_algorithm, kdata, context),
      dcf: await densityWeights(kdata, params),
      seriesDim: axis,
      regularizationWeight: params.regularization,
      patchSize: local ? Array(ndim).fill(params.patch_size) : undefined,
      stride: local ? Array(ndim).fill(params.stride || params.patch_size) : undefined,
      maxIterations: params.iterations,
      callback: iterations(context, "PDHG", params.iterations),
    });
    recon.regularizationWeight *= await imageScale((await recon.directReconstruction(kdata)).data);
    return recon.forward(kdata);
  },
});
