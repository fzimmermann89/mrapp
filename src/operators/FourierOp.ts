import { TrajType } from '../data/enums.ts'
import type { KTrajectory } from '../data/KTrajectory.ts'
import type { SpatialDimension } from '../data/SpatialDimension.ts'
import { keepCreated } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { CartesianSamplingOp } from './CartesianSamplingOp.ts'
import { FastFourierOp } from './FastFourierOp.ts'
import { LinearOperator } from './LinearOperator.ts'
import { NonUniformFastFourierOp } from './NonUniformFastFourierOp.ts'
import type { Direction } from './NonUniformFastFourierOp.ts'

/** The part of k-space data that `FourierOp.fromKData` uses. */
export interface KDataLike {
  /** Header with the sizes of the image and of the encoded k-space. */
  header: { reconMatrix: SpatialDimension; encodingMatrix: SpatialDimension }
  /** The k-space trajectory. */
  traj: KTrajectory
}

/**
 * Fourier Operator from images `(*other, coils, z, y, x)` to k-space data `(*other, coils, k2, k1, k0)`.
 *
 * This is the recommended operator for all Fourier transformations. It detects from the trajectory which directions
 * need no transform, a fast Fourier transform with sorting of the Cartesian samples, or a non-uniform fast Fourier
 * transform, and includes the padding or cropping from the reconstruction matrix to the encoding matrix.
 *
 * The operator reads the trajectory during setup and is made with `await FourierOp.create(...)`, or with
 * `await FourierOp.fromKData(...)` to match the trajectory and header of k-space data.
 */
export class FourierOp extends LinearOperator {
  /** The adjoint is used as the backward of the forward and the other way round. */
  static override adjointAsBackward = true
  /** Directions (-3, -2, -1 for z, y, x) with a fast Fourier transform. */
  readonly fftDims: number[]
  /** Directions (-3, -2, -1 for z, y, x) with a non-uniform fast Fourier transform. */
  readonly nufftDims: number[]
  /** The fast Fourier transform along `fftDims`, or `null` if there is none. */
  readonly fastFourierOp: FastFourierOp | null
  /** The sorting of the Cartesian samples, or `null` without a fast Fourier transform. */
  readonly cartSamplingOp: CartesianSamplingOp | null
  /** The non-uniform fast Fourier transform along `nufftDims`, or `null` if there is none. */
  readonly nonUniformFastFourierOp: NonUniformFastFourierOp | null
  /** The Gram operator, kept after its first use. */
  private cachedGram?: LinearOperator

  /** Use `FourierOp.create` or `FourierOp.fromKData`. */
  private constructor(
    fftDims: number[],
    nufftDims: number[],
    fastFourierOp: FastFourierOp | null,
    cartSamplingOp: CartesianSamplingOp | null,
    nonUniformFastFourierOp: NonUniformFastFourierOp | null,
  ) {
    super()
    this.fftDims = fftDims
    this.nufftDims = nufftDims
    this.fastFourierOp = fastFourierOp
    this.cartSamplingOp = cartSamplingOp
    this.nonUniformFastFourierOp = nonUniformFastFourierOp
  }

  /**
   * Create the operator.
   *
   * A direction with a single trajectory value and an encoding matrix of one is not transformed. Directions on a
   * Cartesian grid use the fast Fourier transform and the others the non-uniform one. If both are present and the
   * Cartesian directions are not aligned with the k-space dimensions (kx along k0, ky along k1, kz along k2), the
   * non-uniform transform is used for all directions, with a warning.
   *
   * @param reconMatrix - Size of the reconstructed image.
   * @param encodingMatrix - Size of the encoded k-space.
   * @param traj - The k-space trajectory at which the frequencies are sampled.
   * @returns The Fourier operator.
   */
  static async create(reconMatrix: SpatialDimension, encodingMatrix: SpatialDimension, traj: KTrajectory): Promise<FourierOp> {
    const [typeKzyx, typeK210] = [await traj.typeAlongKzyx(), await traj.typeAlongK210()]
    const along = (matrix: SpatialDimension, dims: number[]): number[] => dims.map((d) => matrix.zyx.at(d)!)
    // a single value needs no transform only if the direction is not encoded
    const transformed = [-3, -2, -1].filter((dim) => !(typeKzyx[dim + 3] & TrajType.SINGLEVALUE && encodingMatrix.zyx[dim + 3] === 1))
    let fftDims = transformed.filter((dim) => typeKzyx[dim + 3] & TrajType.ONGRID)
    let nufftDims = transformed.filter((dim) => !fftDims.includes(dim))

    let nonUniformFastFourierOp: NonUniformFastFourierOp | null = null
    if (nufftDims.length) {
      const fftDimsK210 = [-3, -2, -1].filter((dim) => typeK210[dim + 3] & TrajType.ONGRID && !(typeK210[dim + 3] & TrajType.SINGLEVALUE))
      if (fftDims.join() !== fftDimsK210.join()) {
        console.warn(
          'If both FFT and NUFFT dims are present, Cartesian FFT dims need to be aligned with the k-space dimension, ' +
            'i.e. kx along k0, ky along k1 and kz along k2. We are going to use NUFFT for all dimensions. Creating ' +
            'your own FourierOp with the desired combination of FFT and NUFFT dimensions might be more efficient.',
        )
        nufftDims = transformed
        fftDims = []
      }
      nonUniformFastFourierOp = await NonUniformFastFourierOp.create(nufftDims as Direction[], along(reconMatrix, nufftDims), along(encodingMatrix, nufftDims), traj)
    }
    let fastFourierOp: FastFourierOp | null = null
    let cartSamplingOp: CartesianSamplingOp | null = null
    if (fftDims.length) {
      fastFourierOp = new FastFourierOp({ dims: fftDims, reconMatrix: along(reconMatrix, fftDims), encodingMatrix: along(encodingMatrix, fftDims) })
      cartSamplingOp = await CartesianSamplingOp.create(encodingMatrix, traj)
    }
    return new FourierOp(fftDims, nufftDims, fastFourierOp, cartSamplingOp, nonUniformFastFourierOp)
  }

  /**
   * Create the operator matching the trajectory and header of k-space data.
   *
   * @param kdata - k-space data, or any object with its trajectory and the matrices of its header.
   * @param reconShape - Size of the reconstructed image. Defaults to the recon matrix of the header.
   * @returns The Fourier operator.
   */
  static fromKData(kdata: KDataLike, reconShape?: SpatialDimension): Promise<FourierOp> {
    return FourierOp.create(reconShape ?? kdata.header.reconMatrix, kdata.header.encodingMatrix, kdata.traj)
  }

  /**
   * Apply the forward Fourier operation, from image to k-space.
   *
   * Depending on the trajectory this is a non-uniform fast Fourier transform, a fast Fourier transform followed by the
   * Cartesian sampling, or both.
   *
   * @param x - Coil images with shape `(*other, coils, z, y, x)`.
   * @returns Coil k-space data with shape `(*other, coils, k2, k1, k0)`.
   */
  forward(x: Tensor): Tensor {
    let y = x
    if (this.nonUniformFastFourierOp) y = this.nonUniformFastFourierOp.forward(y)
    if (this.fastFourierOp && this.cartSamplingOp) y = this.cartSamplingOp.forward(this.fastFourierOp.forward(y))
    return y
  }

  /**
   * Apply the adjoint Fourier operation, from k-space to image.
   *
   * @param y - Coil k-space data with shape `(*other, coils, k2, k1, k0)`.
   * @returns Coil images with shape `(*other, coils, z, y, x)`.
   */
  adjoint(y: Tensor): Tensor {
    let x = y
    if (this.fastFourierOp && this.cartSamplingOp) x = this.fastFourierOp.adjoint(this.cartSamplingOp.adjoint(x))
    if (this.nonUniformFastFourierOp) x = this.nonUniformFastFourierOp.adjoint(x)
    return x
  }

  /**
   * The Gram operator `F.H @ F`.
   *
   * It is a `FourierGramOp`, a Toeplitz convolution and a masking of the Cartesian k-space, where that is possible. If
   * a non-uniform transform is combined with a Cartesian sampling that differs along the non-uniform directions, it is
   * the composition of adjoint and forward. The result is cached and its tensors are kept alive.
   */
  override get gram(): LinearOperator {
    if (!this.cachedGram) {
      const mask = this.cartSamplingOp?.gram.mask
      const supported = !this.nonUniformFastFourierOp || !mask || this.nufftDims.every((d) => mask.shape.at(d) === 1)
      this.cachedGram = keepCreated(() => (supported ? new FourierGramOp(this) : this.H.compose(this)))
    }
    return this.cachedGram
  }
}

/**
 * Gram operator `F.H @ F` of a `FourierOp`.
 *
 * Uses a convolution, implemented as a multiplication in Fourier space, for the non-uniform transforms and a
 * multiplication with the sampling counts in Fourier space for the Cartesian part. Use `FourierOp.gram` to create it.
 */
export class FourierGramOp extends LinearOperator {
  /** Gram operator of the Cartesian part: transform, masking and inverse transform. `null` if there is none. */
  readonly fastFourierGram: LinearOperator | null = null
  /** Gram operator of the non-uniform transform, or `null` if there is none. */
  readonly nufftGram: LinearOperator | null = null

  /**
   * @param fourierOp - The Fourier operator to create the Gram operator for.
   * @throws If a non-uniform transform is combined with a Cartesian sampling that differs along the non-uniform
   *   directions.
   */
  constructor(fourierOp: FourierOp) {
    super()
    const { fastFourierOp, cartSamplingOp, nonUniformFastFourierOp, nufftDims } = fourierOp
    if (fastFourierOp && cartSamplingOp) {
      const samplingGram = cartSamplingOp.gram
      if (nonUniformFastFourierOp && samplingGram.mask && nufftDims.some((d) => samplingGram.mask!.shape.at(d) !== 1)) {
        throw new Error('FourierGramOp does not support non-uniform FFTs combined with Cartesian sampling that differs along the NUFFT dimensions.')
      }
      this.fastFourierGram = fastFourierOp.H.compose(samplingGram).compose(fastFourierOp) as LinearOperator
    }
    if (nonUniformFastFourierOp) this.nufftGram = nonUniformFastFourierOp.gram
  }

  /**
   * Apply the Gram operator `F.H @ F` of the Fourier operator.
   *
   * @param x - Coil images with shape `(*other, coils, z, y, x)`.
   * @returns Coil images of the same shape.
   */
  forward(x: Tensor): Tensor {
    let y = x
    if (this.nufftGram) y = this.nufftGram.forward(y)
    if (this.fastFourierGram) y = this.fastFourierGram.forward(y)
    return y
  }

  /**
   * Apply the Gram operator, which is self-adjoint.
   *
   * @param x - Coil images with shape `(*other, coils, z, y, x)`.
   * @returns Coil images of the same shape.
   */
  adjoint(x: Tensor): Tensor {
    return this.forward(x)
  }

  /** The adjoint, which is the operator itself. */
  override get H(): this {
    return this
  }
}
