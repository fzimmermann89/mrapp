import { defineKernels, kernelHead, run } from '../backend/device.ts'
import { META_INPUTS, Tensor, stridedMeta, stridedPositions } from '../tensor/index.ts'

/**
 * WGSL function of the Bessel function: rational approximations for small and asymptotic expansions for large
 * arguments, with an error below 3e-6.
 */
const BESSEL_J1 = `
fn besselJ1(x: f32) -> f32 {
  let ax = abs(x);
  if (ax < 8.0) {
    let y = x * x;
    let p = x * (72362614232.0 + y * (-7895059235.0 + y * (242396853.1 + y * (-2972611.439 + y * (15704.48260 + y * -30.16036606)))));
    let q = 144725228442.0 + y * (2300535178.0 + y * (18583304.74 + y * (99447.43394 + y * (376.9991397 + y))));
    return p / q;
  }
  let z = 8.0 / ax;
  let y = z * z;
  let xx = ax - 2.356194491;
  let p = 1.0 + y * (0.183105e-2 + y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * -0.240337019e-6)));
  let q = 0.04687499995 + y * (-0.2002690873e-3 + y * (0.8449199096e-5 + y * (-0.88228987e-6 + y * 0.105787412e-6)));
  return sign(x) * sqrt(0.636619772 / ax) * (cos(xx) * p - z * sin(xx) * q);
}`

/** Kernel that applies the Bessel function to each element. */
const kernel = defineKernels(
  'besselJ1',
  [[]],
  () => `${BESSEL_J1}
${kernelHead(`@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;`)}
  ${stridedPositions(1, META_INPUTS)}
  O[i] = besselJ1(X[p0]);
}`,
)

/**
 * Bessel function of the first kind of order one, element-wise. Not differentiable.
 *
 * @param x - Real tensor, which is cast to float32.
 * @returns `J1(x)` as float32 tensor of the same shape, with an absolute error below 3e-6.
 */
export function besselJ1(x: Tensor): Tensor {
  const input = x.cast('float32')
  const out = Tensor.empty(input.shape, 'float32')
  run(...kernel(), stridedMeta(input.shape, [input]), [{ buffer: input.storage.buffer }, { buffer: out.storage.buffer, write: true }], out.size, 4)
  return out
}
