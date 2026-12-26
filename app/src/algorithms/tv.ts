import * as mr2 from "mr2";
import { algorithm } from "./algorithm";
import { imageFields, initialImage, iterations, regularized } from "./shared";

const { FiniteDifferenceOp, ProximableFunctionalSeparableSum } = mr2.operators;
const { L21Norm, L2NormSquared } = mr2.operators.functionals;

export const tv = algorithm({
  id: "tv",
  name: "TV",
  description: "Total variation reduces noise while preserving sharp edges.",
  fields: [...imageFields, ...regularized(0.6)],
  async run(kdata, params, context) {
    const { op, image, weight, dims } = await initialImage(kdata, params, context);
    const f = new ProximableFunctionalSeparableSum(new L2NormSquared({ target: kdata.data }), new L21Norm({ groupDims: 0, weight }));
    const [result] = await mr2.algorithms.pdhg(f, null, op.vstack(new FiniteDifferenceOp(dims)), [image], {
      maxIterations: params.iterations,
      callback: iterations(context, "PDHG", params.iterations),
    });
    return mr2.data.IData.fromTensorAndKHeader(result, kdata.header);
  },
});
