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
  header: { reconMatrix: SpatialDimension; encodingMatrix: SpatialDimension }
  traj: KTrajectory
}

/**
 * Fourier Operator from images `(*other, coils, z, y, x)` to k-space data `(*other, coils, k2, k1, k0)`.
 *
 * Detects from the trajectory which directions need no transform, a fast Fourier transform with sorting of the
 * Cartesian samples, or a non-uniform fast Fourier transform, and includes the padding or cropping from the
 * reconstruction matrix to the encoding matrix.
 */
export class FourierOp extends LinearOperator {
  static override adjointAsBackward = true
  /** Directions (-3, -2, -1 for z, y, x) with a fast and with a non-uniform Fourier transform. */
  readonly fftDims: number[]
  readonly nufftDims: number[]
  readonly fastFourierOp: FastFourierOp | null
  readonly cartSamplingOp: CartesianSamplingOp | null
  readonly nonUniformFastFourierOp: NonUniformFastFourierOp | null
  private cachedGram?: LinearOperator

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
   * Create the operator for an image of size `reconMatrix`, an encoded k-space of size `encodingMatrix` and the
   * trajectory `traj`.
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

  /** Create the operator matching the trajectory and header of k-space data. `reconShape` defaults to the recon matrix of the header. */
  static fromKData(kdata: KDataLike, reconShape?: SpatialDimension): Promise<FourierOp> {
    return FourierOp.create(reconShape ?? kdata.header.reconMatrix, kdata.header.encodingMatrix, kdata.traj)
  }

  /** Transform coil images `(*other, coils, z, y, x)` to k-space `(*other, coils, k2, k1, k0)`. */
  forward(x: Tensor): Tensor {
    let y = x
    if (this.nonUniformFastFourierOp) y = this.nonUniformFastFourierOp.forward(y)
    if (this.fastFourierOp && this.cartSamplingOp) y = this.cartSamplingOp.forward(this.fastFourierOp.forward(y))
    return y
  }

  /** Transform k-space data `(*other, coils, k2, k1, k0)` to coil images `(*other, coils, z, y, x)`. */
  adjoint(y: Tensor): Tensor {
    let x = y
    if (this.fastFourierOp && this.cartSamplingOp) x = this.fastFourierOp.adjoint(this.cartSamplingOp.adjoint(x))
    if (this.nonUniformFastFourierOp) x = this.nonUniformFastFourierOp.adjoint(x)
    return x
  }

  /** The Gram operator, as a Toeplitz convolution and a masking of the Cartesian k-space where possible. */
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
 * Uses a convolution for the non-uniform transforms and a multiplication with the sampling counts in Fourier
 * space for the Cartesian part. Use `FourierOp.gram` to create it.
 */
export class FourierGramOp extends LinearOperator {
  readonly fastFourierGram: LinearOperator | null = null
  readonly nufftGram: LinearOperator | null = null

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

  forward(x: Tensor): Tensor {
    let y = x
    if (this.nufftGram) y = this.nufftGram.forward(y)
    if (this.fastFourierGram) y = this.fastFourierGram.forward(y)
    return y
  }

  adjoint(x: Tensor): Tensor {
    return this.forward(x)
  }

  override get H(): this {
    return this
  }
}
