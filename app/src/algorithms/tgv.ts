import * as mr2 from "mr2";
import { algorithm } from "./algorithm";
import { imageFields, initialImage, iterations, regularized } from "./shared";

const { FiniteDifferenceOp, IdentityOp, LinearOperatorMatrix, ProximableFunctionalSeparableSum, SymmetrizedGradientOp, ZeroOp } = mr2.operators;
const { L21Norm, L2NormSquared } = mr2.operators.functionals;

export const tgv = algorithm({
  id: "tgv",
  name: "TGV",
  description: "Second-order total generalized variation preserves edges and smooth intensity changes.",
  fields: [
    ...imageFields,
    ...regularized(0.6),
    {
      key: "second_order_ratio", group: "solver", type: "number", title: "Second-order weight ratio", default: 0.75, minimum: 0,
      description: "Scales the penalty on changes in the image gradient relative to the first-order penalty.",
    },
  ],
  async run(kdata, params, context) {
    const { op, image, weight, dims } = await initialImage(kdata, params, context);
    // the TGV reconstruction example of MRtwo, with the encoding of the scan in place of the 2D FFT
    const gradient = new FiniteDifferenceOp(dims, "forward");
    const symmetric = new SymmetrizedGradientOp(dims, "backward");
    const zero = new ZeroOp();
    const operator = new LinearOperatorMatrix([
      [op, zero],
      [gradient, new IdentityOp().neg()],
      [zero, symmetric],
    ]);
    const f = new ProximableFunctionalSeparableSum(
      new L2NormSquared({ target: kdata.data }),
      new L21Norm({ groupDims: 0, weight }),
      new L21Norm({ groupDims: [0, 1], weight: weight * params.second_order_ratio }),
    );
    // account for the encoding not being unitary and for 3D gradients in the PDHG steps
    const norm = await mr2.tidyAsync(async (own) => own(await op.operatorNorm(own(() => new mr2.Generator(0).randn(image.shape, image.dtype)))).max().item());
    const stepsize = 0.95 / Math.sqrt(norm ** 2 + 8 * dims.length + 2);
    const [result] = await mr2.algorithms.pdhg(f, null, operator, [image, mr2.zeros([dims.length, ...image.shape], image.dtype)], {
      primalStepsize: stepsize,
      dualStepsize: stepsize,
      maxIterations: params.iterations,
      callback: iterations(context, "PDHG", params.iterations),
    });
    return mr2.data.IData.fromTensorAndKHeader(result, kdata.header);
  },
});
