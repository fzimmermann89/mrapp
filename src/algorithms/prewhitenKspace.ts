import { KData } from '../data/KData.ts'
import type { KNoise } from '../data/KNoise.ts'
import { Tensor, cholesky, einsum, solveTriangular, tidy } from '../tensor/index.ts'

/** Apply the inverse Cholesky factor of the noise covariance to data `(..., coils, k2, k1, k0)`. */
export function prewhitenTensor(data: Tensor, knoise: KNoise): Tensor {
  return tidy(() => {
    const noise = knoise.data.flatten(-3)
    const noiseCov = einsum('... coil1 samples, ... coil2 samples -> ... coil1 coil2', noise, noise.conj()).div(noise.shape.at(-1)!)
    // solving the triangular system is numerically more stable than inverting the matrix
    return solveTriangular(cholesky(noiseCov), data.flatten(-3), false).reshape(data.shape)
  })
}

/**
 * Decorrelate the coils of k-space data with the noise prewhitening matrix.
 *
 * The noise covariance `N = L L^H` is estimated from `knoise` and `L^-1` is applied to the data, multiplied by
 * the square root of `scaleFactor`, which adjusts for the noise bandwidth and the difference in sampling rate
 * between noise and data: `scaleFactor = (T_acq_dwell / T_noise_dwell) * NoiseReceiverBandwidthRatio`.
 * Noise with more than one sample in the other dimensions gives one covariance each; singleton dimensions
 * broadcast. Returns a prewhitened copy.
 */
export function prewhitenKspace(kdata: KData, knoise: KNoise, scaleFactor: number | Tensor = 1.0): KData {
  const scale = scaleFactor instanceof Tensor ? scaleFactor.sqrt() : Math.sqrt(scaleFactor)
  return new KData(kdata.header.clone(), prewhitenTensor(kdata.data, knoise).mul(scale), kdata.traj.clone())
}
