/** Optional image processing after the reconstruction and before a quantitative fit. */
import * as mr2 from "mr2";
import { fields, type Context, type ParamsOf } from "@/algorithms/algorithm";
import { chosen, denoiser } from "@/networks";
import { imageScale } from "./preprocessing";

const { IData } = mr2.data;
type IData = mr2.data.IData;
type Tensor = mr2.Tensor;

export const denoising = fields([
  {
    key: "post_denoiser", group: "postprocessing", type: "network", role: "denoiser", optional: true, title: "Denoiser",
    description: "Denoise each reconstructed image plane once, before any quantitative fit.",
  },
  {
    key: "post_input_mode", group: "postprocessing", type: "string", title: "Denoiser input", default: "complex",
    enum: ["complex", "magnitude"], visible_when: { post_denoiser: chosen("denoiser") },
    description: "Complex preserves phase. Magnitude discards phase before denoising.",
  },
]);

const equalized = { post_equalization: ["clahe"] };
export const equalization = fields([
  {
    key: "post_equalization", group: "postprocessing", type: "string", title: "Contrast enhancement", default: "none",
    enum: ["none", "clahe"], labels: { none: "Off", clahe: "CLAHE" },
    description: "CLAHE enhances local contrast in each magnitude slice after denoising. It changes saved intensities and can amplify noise.",
  },
  {
    key: "post_clahe_clip_limit", group: "postprocessing", type: "number", title: "Clip limit", default: 2, minimum: 1, maximum: 256,
    visible_when: equalized,
    description: "Maximum histogram bin count relative to a uniform histogram. Higher limits increase local contrast.",
  },
  {
    key: "post_clahe_tile_size", group: "postprocessing", type: "integer", title: "Tile size (pixels)", default: 32, minimum: 8,
    visible_when: equalized,
    description: "Side length of each square histogram region. Smaller tiles emphasize finer detail.",
  },
]);

/** Denoise each image plane once with the chosen network. */
async function denoiseImage(image: IData, params: ParamsOf<typeof denoising>, context: Context): Promise<IData> {
  const magnitude = params.post_input_mode === "magnitude";
  const kind = { coilwise: context.coils === 1 || image.data.shape.at(-4)! > 1, magnitude };
  const denoise = await denoiser("post_denoiser", params, context, kind, await imageScale(image.data));
  if (!magnitude) return new IData(await denoise(image.data), image.header);
  const input = mr2.tidy(() => image.data.abs().cast("complex64"));
  const clean = await denoise(input);
  return new IData(mr2.step([input, clean], () => clean.real().clamp(0).cast(image.data.dtype)), image.header);
}

/** Positions of `size` elements of a dimension of `n` that is continued by reflection without repeating its edge. */
const reflected = (n: number, size: number) => Int32Array.from({ length: size }, (_, i) => (i < n ? i : 2 * n - 2 - i));

/** Contrast-limited adaptive histogram equalization: equalize each RSS plane and apply the same gain to all coils. */
async function clahe(data: Tensor, tileSize: number, clipLimit: number): Promise<Tensor> {
  if (clipLimit === 1) return data;
  const [h, w] = data.shape.slice(-2);
  const tile = Math.min(tileSize, h, w);
  const [rows, cols] = [Math.ceil(h / tile), Math.ceil(w / tile)];
  const bins = 256;
  const magnitude = mr2.tidy(() => mr2.utils.vectorNorm(data, -4, true));
  const count = magnitude.size / (h * w);
  const normalized = mr2.tidy(() => {
    const planes = magnitude.reshape([count, h, w]);
    return planes.div(planes.max([-2, -1], true).clamp(1e-38));
  });
  // the bin of every pixel in the histograms of all tiles, read back because the library adds at indices of the host
  const bin = await mr2.tidyAsync((own) => {
    const padded = own(() => normalized.indexSelect(1, reflected(h, rows * tile)).indexSelect(2, reflected(w, cols * tile)));
    const tiles = own(() => mr2.utils.rearrange(padded, "plane (row y) (col x) -> (plane row col) (y x)", { row: rows, col: cols }));
    return own(() => tiles.mul(bins).floor().clamp(0, bins - 1).add(mr2.arange(tiles.shape[0]).mul(bins).unsqueeze(-1)).cast("int32").flatten()).data();
  });
  const result = mr2.tidy(() => {
    let hist = mr2.ones([bin.length]).indexAdd(0, bin as Int32Array, count * rows * cols * bins).reshape([count, rows, cols, bins]).div(tile ** 2);
    // redistribute the excess in proportion to the space left below the cap
    const cap = clipLimit / bins;
    hist = hist.clamp(undefined, cap);
    const excess = hist.sum(-1, true).rsub(1).clamp(0);
    hist = hist.add(hist.rsub(cap).mul(excess.div(excess.add(clipLimit - 1))));
    // interpolate between neighboring tiles and intensity bins, with zero anchored at zero
    const cdf = hist.cumsum(-1).pad([[1, 0]]);
    const intensity = normalized.mul(2).sub(1).mul(bins / (bins + 1));
    const y = mr2.arange(h).add(0.5).mul(2 / (rows * tile)).sub(1).reshape([1, h, 1]).expand([count, h, w]);
    const x = mr2.arange(w).add(0.5).mul(2 / (cols * tile)).sub(1).reshape([1, 1, w]).expand([count, h, w]);
    const grid = mr2.stack([intensity, x, y], -1).unsqueeze(1);
    const mapped = mr2.operators.gridSample(cdf.unsqueeze(1), grid, { paddingMode: "border", alignCorners: false }).reshape([count, h, w]);
    const gain = mr2.where(normalized.gt(0), mapped.div(mr2.where(normalized.gt(0), normalized, 1)), 1);
    return data.mul(gain.reshape(magnitude.shape));
  });
  magnitude.dispose();
  normalized.dispose();
  return result;
}

/** Apply the steps that the settings ask for: denoising, then contrast enhancement. */
export async function postprocess(image: IData, settings: Record<string, unknown>, context: Context): Promise<IData> {
  const params = settings as Partial<ParamsOf<typeof denoising> & ParamsOf<typeof equalization>>;
  if (params.post_denoiser && params.post_denoiser !== "none") {
    context.progress("Denoising");
    image = await denoiseImage(image, params as ParamsOf<typeof denoising>, context);
  }
  if (params.post_equalization === "clahe") {
    context.progress("CLAHE");
    image = new IData(await clahe(image.data, params.post_clahe_tile_size!, params.post_clahe_clip_limit!), image.header);
  }
  return image;
}
