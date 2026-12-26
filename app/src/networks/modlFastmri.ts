/** The network of the MoDL example of MRtwo, which `models/export_modl.py` exports with the weights of its iterations. */
import { network, plain } from "./network";

export const modlFastmri = network({
  id: "modl-fastmri",
  name: "MoDL fastMRI",
  description: "Residual CNN of an unrolled reconstruction with 8 iterations, trained on T1-weighted fastMRI brain scans with Cartesian sampling, 12-fold random undersampling and several coils.",
  role: "modl",
  file: "modl-fastmri.onnx",
  megabytes: 1.5,
  fields: [],
  weights: [0.2973, 0.3269, 0.3176, 0.3193, 0.3268, 0.3258, 0.3559, 0.5012],
  initialIterations: 5,
  maximumNoise: 0.09,
  build: plain,
});
