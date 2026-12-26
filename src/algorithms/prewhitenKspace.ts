import { KData } from '../data/KData.ts'
import type { KNoise } from '../data/KNoise.ts'
import { Tensor, cholesky, einsum, solveTriangular, tidy } from '../tensor/index.ts'

/**
 * Decorrelate the coils of a tensor with the noise prewhitening matrix.
 *
 * The noise covariance `N = L L^H` of the coils is estimated from all samples of the noise measurement and `L^-1`
 * is applied to the data by solving the triangular system.
 *
 * @param data - Data, shape `(..., coils, k2, k1, k0)`.
 * @param knoise - Noise measurements with the same coils.
 * @returns Prewhitened data with the shape of `data`.
 */
export function prewhitenTensor(data: Tensor, knoise: KNoise): Tensor {
  return tidy(() => {
    const noise = knoise.data.flatten(-3)
    const noiseCov = einsum('... coil1 samples, ... coil2 samples -> ... coil1 coil2', noise, noise.conj()).div(noise.shape.at(-1)!)
    // solving the triangular system is numerically more stable than inverting the matrix
    return solveTriangular(cholesky(noiseCov), data.flatten(-3), false).reshape(data.shape)
  })
}

/**
 * Calculate the noise prewhitening matrix and decorrelate the coils.
 *
 * Steps:
 * - Calculate the noise correlation matrix `N`.
 * - Carry out the Cholesky decomposition `L L^H = N`.
 * - Apply the noise decorrelation matrix `D = L^-1` to the k-space data.
 *
 * More information can be found in [ISMa], [HAN2014] and [ROE1990].
 *
 * If the noise data have more than one sample in the other dimensions (batch, slice, ...), the covariance matrix
 * is calculated independently for each of them. Singleton leading dimensions of the noise broadcast over the
 * matching dimensions of the k-space data.
 *
 * References:
 * - [ISMa] ISMRMRD Python tools https://github.com/ismrmrd/ismrmrd-python-tools
 * - [HAN2014] Hansen M, Kellman P (2014) Image reconstruction: An overview for clinicians. JMRI 41(3)
 *   https://doi.org/10.1002/jmri.24687
 * - [ROE1990] Roemer P, Mueller O (1990) The NMR phased array. MRM 16(2) https://doi.org/10.1002/mrm.1910160203
 *
 * @param kdata - K-space data.
 * @param knoise - Noise measurements.
 * @param scaleFactor - The prewhitened data are multiplied by its square root. Used to adjust for the effective
 *   noise bandwidth and the difference in sampling rate between noise calibration and measurement:
 *   `scaleFactor = (T_acq_dwell / T_noise_dwell) * NoiseReceiverBandwidthRatio`.
 * @returns Prewhitened copy of the k-space data, with cloned header and trajectory.
 */
export function prewhitenKspace(kdata: KData, knoise: KNoise, scaleFactor: number | Tensor = 1.0): KData {
  const scale = scaleFactor instanceof Tensor ? scaleFactor.sqrt() : Math.sqrt(scaleFactor)
  return new KData(kdata.header.clone(), prewhitenTensor(kdata.data, knoise).mul(scale), kdata.traj.clone())
}
