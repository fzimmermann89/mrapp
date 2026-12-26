import * as mr2 from "mr2";
import { noiseLevel, separateSliceStacks } from "@/worker/preprocessing";
import { algorithm } from "./algorithm";
import { acquisition, coilSensitivities, densityCompensation, densityWeights, imageFields, iterations } from "./shared";

const local = { mode: ["local"] };

export const lowRank = algorithm({
  id: "low_rank",
  name: "Low rank",
  description: "Reconstruct related frames, echoes or contrasts together, globally or in local patches.",
  fields: [
    ...imageFields,
    ...densityCompensation,
    {
      key: "mode", group: "solver", type: "string", title: "Mode", default: "local", enum: ["global", "local"],
      description: "Global shares structure across the full image. Local compares corresponding patches across frames.",
    },
    {
      key: "series_dim", group: "solver", type: "integer", title: "Series axis", default: 0, minimum: 0,
      description: "Zero-based axis of frames, echoes or contrasts before the coil and spatial axes. Slices stay independent.",
    },
    {
      key: "patch_size", group: "solver", type: "integer", title: "Local patch size", default: 4, minimum: 1, visible_when: local,
      description: "Side length in pixels for 2D patches or voxels for 3D patches. Only used in Local mode.",
    },
    {
      key: "stride", group: "solver", type: "integer", title: "Local patch stride", default: 2, minimum: 0, visible_when: local,
      description: "Step between patches, a divisor of the patch size. Smaller steps increase overlap and computation. Zero uses disjoint patches.",
    },
    {
      key: "regularization", group: "solver", type: "number", title: "Regularization", default: 1, minimum: 0,
      description: "Nuclear norm weight relative to the largest singular value of the noise in the image or patch. Higher values remove more noise, lower values preserve more of the differences between frames.",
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
    const size = params.patch_size;
    const stride = params.stride || size;
    if (local && size % stride) throw new Error("The patch size must be a multiple of the stride. Otherwise pixels lie in different numbers of patches, which causes stripes.");
    const recon = await mr2.algorithms.reconstruction.LowRankReconstruction.create({
      kdata,
      csm: await coilSensitivities(params.csm_algorithm, kdata, context),
      dcf: await densityWeights(kdata, params),
      seriesDim: axis,
      regularizationWeight: params.regularization,
      patchSize: local ? Array(ndim).fill(size) : undefined,
      stride: local ? Array(ndim).fill(stride) : undefined,
      maxIterations: params.iterations,
      callback: iterations(context, "PDHG", params.iterations),
    });
    // the largest singular value of the noise in a matrix, divided among the patches that overlap in a pixel
    const image = acquisition(recon).adjoint(kdata.data);
    const [pixels, overlap] = local ? [size ** ndim, (size / stride) ** ndim] : [image.shape.slice(-3).reduce((a, b) => a * b), 1];
    recon.regularizationWeight *= ((await noiseLevel(image)) * (Math.sqrt(pixels) + Math.sqrt(image.shape[axis]))) / overlap;
    return recon.forward(kdata);
  },
});
