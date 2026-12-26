import * as mr2 from "mr2";
import { algorithm } from "./algorithm";
import { imageFields, initialImage, iterations, regularized } from "./shared";

const { LinearOperatorMatrix, ProximableFunctionalSeparableSum, WaveletOp, ZeroPadOp } = mr2.operators;
const { L1Norm, L2NormSquared } = mr2.operators.functionals;

export const wavelet = algorithm({
  id: "wavelet",
  name: "Wavelet",
  description: "Promotes sparse wavelet coefficients in each slice or 3D volume.",
  fields: [...imageFields, ...regularized(1)],
  async run(kdata, params, context) {
    const { op, image, weight, dims } = await initialImage(kdata, params, context);
    const shape = image.shape.slice(-dims.length);
    // a padding of 2 n pixels moves the image by n pixels: the mean penalty of several positions avoids blocky artifacts
    const wavelets = [0, 2, 4, 6].map((padding) => {
      const padded = shape.map((n) => n + (n % 2) + padding);
      return new WaveletOp({ domainShape: padded, dims, waveletName: "db2" }).compose(new ZeroPadOp(dims, shape, padded));
    });
    const penalty = new L1Norm({ weight: weight / wavelets.length });
    const f = new ProximableFunctionalSeparableSum(new L2NormSquared({ target: kdata.data }), ...wavelets.map(() => penalty));
    const operator = new LinearOperatorMatrix([op, ...wavelets].map((row) => [row]));
    const [result] = await mr2.algorithms.pdhg(f, null, operator, [image], {
      maxIterations: params.iterations,
      callback: iterations(context, "PDHG", params.iterations),
    });
    return mr2.data.IData.fromTensorAndKHeader(result, kdata.header);
  },
});
