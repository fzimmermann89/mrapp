/** The score-qmri denoiser, which `models/export_denoiser.py` exports. */
import * as mr2 from "mr2";
import { network } from "./network";

/** Height and width of the input of the network are multiples of this. */
const STRIDE = 16;

/** Positions of the `size` elements from `start` of a dimension of `n` that is continued by reflection without repeating its edge, or by its edge. */
const continued = (n: number, start: number, size: number, reflect: boolean) =>
  Int32Array.from({ length: size }, (_, k) => (reflect ? Math.abs(n - 1 - Math.abs(n - 1 - (k + start))) : Math.min(Math.max(k + start, 0), n - 1)));

export const scoreQmri = network({
  id: "score-qmri",
  name: "score-qmri",
  description: "UNet for complex MR images of the brain, conditioned on the noise level and the contrast.",
  role: "denoiser",
  file: "score-qmri.onnx",
  megabytes: 57,
  fields: [
    {
      key: "noise", type: "string", title: "Noise level", default: "auto", enum: ["auto", "manual"],
      description: "Auto measures the noise in the image. Manual takes a level that you set.",
    },
    {
      key: "noise_percent", type: "number", title: "Noise level (%)", default: 5, minimum: 0.001, visible_when: { noise: ["manual"] },
      description: "Noise as a percentage of the image’s 99th percentile magnitude. Higher values remove more noise and more fine detail.",
    },
    {
      key: "contrast", type: "string", title: "Contrast", default: "t2w", enum: ["t2w", "t1w", "flair", "m0"],
      labels: { t1w: "T1-weighted", t2w: "T2-weighted", flair: "FLAIR", m0: "M0" },
      description: "Select the acquired image contrast for score-qmri conditioning.",
    },
    {
      key: "output_head", type: "string", title: "Output", default: "sharp", enum: ["standard", "sharp"],
      description: "Standard uses the main EDM prediction. Sharp uses the auxiliary head trained with SSIM and L1.",
    },
  ],
  /** The image kind that the network was trained with follows from the contrast, from whether the planes are magnitudes and from whether they are images of single coils. */
  build(model, params, { coilwise, magnitude, noise }) {
    // DatasetKind of the training of score-qmri
    const kind = magnitude ? { t1w: 9, t2w: 10, flair: 11, m0: 13 }[params.contrast] : params.contrast === "m0" ? 12 : { t1w: 0, t2w: 2, flair: 4 }[params.contrast] + Number(!coilwise);
    const head = Number(params.output_head === "sharp");
    return async (plane) => {
      const [h, w] = plane.shape.slice(2);
      const [top, left] = [h, w].map((n) => ((STRIDE - (n % STRIDE)) % STRIDE) >> 1);
      const reflect = Math.min(h, w) > 8;
      const [rows, columns] = [continued(h, -top, Math.ceil(h / STRIDE) * STRIDE, reflect), continued(w, -left, Math.ceil(w / STRIDE) * STRIDE, reflect)];
      const inputs = mr2.tidy(() => [plane.indexSelect(2, rows).indexSelect(3, columns), mr2.tensor(params.noise === "auto" ? noise : params.noise_percent / 100), mr2.tensor(kind, { dtype: "int32" })]);
      const outputs = await model.forward(...inputs);
      return mr2.step([inputs, outputs], () => outputs[head].narrow(2, top, h).narrow(3, left, w));
    };
  },
});
