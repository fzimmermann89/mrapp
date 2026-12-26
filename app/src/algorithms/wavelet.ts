import * as mr2 from "mr2";
import { algorithm } from "./algorithm";
import { imageFields, initialImage, iterations, regularized } from "./shared";

const { ProximableFunctionalSeparableSum, WaveletOp, ZeroPadOp } = mr2.operators;
const { L1Norm, L2NormSquared } = mr2.operators.functionals;

export const wavelet = algorithm({
  id: "wavelet",
  name: "Wavelet",
  description: "Promotes sparse wavelet coefficients in each slice or 3D volume.",
  fields: [...imageFields, ...regularized],
  async run(kdata, params, context) {
    const { op, image, weight, dims } = await initialImage(kdata, params, context);
    const shape = image.shape.slice(-dims.length);
    const padded = shape.map((n) => n + (n % 2));
    const wavelet = new WaveletOp({ domainShape: padded, dims, waveletName: "db2" }).compose(new ZeroPadOp(dims, shape, padded));
    const f = new ProximableFunctionalSeparableSum(new L2NormSquared({ target: kdata.data }), new L1Norm({ weight }));
    const [result] = await mr2.algorithms.pdhg(f, null, op.vstack(wavelet), [image], {
      maxIterations: params.iterations,
      callback: iterations(context, "PDHG", params.iterations),
    });
    return mr2.data.IData.fromTensorAndKHeader(result, kdata.header);
  },
});
