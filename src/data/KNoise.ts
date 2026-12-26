import { tensor } from '../tensor/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { Dataclass, registerMr2 } from './Dataclass.ts'
import { isNoiseAcquisition } from './acqFilters.ts'
import type { AcquisitionHead } from './acqFilters.ts'
import { readIsmrmrd } from './ismrmrd/readIsmrmrd.ts'
import type { IsmrmrdSource } from './ismrmrd/readIsmrmrd.ts'

/** MR raw data / k-space data of noise measurements. */
export class KNoise extends Dataclass {
  /** Complex k-space data of the noise measurements with shape `(*other, coils, k2, k1, k0)`. */
  data: Tensor

  /**
   * @param data - K-space data of noise measurements, shape `(*other, coils, k2, k1, k0)`.
   */
  constructor(data: Tensor) {
    super()
    this.data = data
  }

  /**
   * Load noise measurements from an MR2 or ISMRMRD HDF5 file.
   *
   * @param source - Content of the file, a browser `File` or `Blob`, or under Node the path of the file.
   * @param options.datasetIdx - Index of the dataset group among the sorted names (a converter creates `dataset`,
   *   `dataset_1`, ...). Default -1, the last one. Only used for ISMRMRD files.
   * @param options.acquisitionFilterCriterion - Function that returns `true` if an acquisition is to be included.
   *   Default: the noise measurements.
   * @returns The noise measurements. From an ISMRMRD file the data have the shape `(acquisitions, coils, 1, 1, k0)`.
   * @throws If no acquisition is selected or the selected acquisitions differ in the number of coils or samples.
   */
  static override async fromFile<T extends Dataclass>(
    this: abstract new (...args: never[]) => T,
    source: IsmrmrdSource,
    options: { datasetIdx?: number; acquisitionFilterCriterion?: (acquisition: AcquisitionHead) => boolean } = {},
  ): Promise<T> {
    if (source instanceof Blob) source = await source.arrayBuffer()
    const { datasetIdx = -1, acquisitionFilterCriterion = isNoiseAcquisition } = options
    if (await KNoise.isMr2File(source)) return super.fromFile<T>(source)
    const { acquisitions } = await readIsmrmrd(source, { dataset: datasetIdx })
    const keep = Array.from({ length: acquisitions.length }, (_, i) => i).filter((i) =>
      acquisitionFilterCriterion({ flags: acquisitions.flags[i], active_channels: acquisitions.active_channels[i] }),
    )
    if (!keep.length) throw new Error('No noise measurements found')
    const [nCoils, nK0] = [acquisitions.active_channels[keep[0]], acquisitions.number_of_samples[keep[0]]]
    const values = new Float32Array(keep.length * nCoils * nK0 * 2)
    keep.forEach((i, k) => {
      if (acquisitions.data[i].length !== 2 * nCoils * nK0) throw new Error('Noise measurements must have the same number of coils and samples')
      values.set(acquisitions.data[i], k * nCoils * nK0 * 2)
    })
    return new KNoise(tensor(values, { shape: [keep.length, nCoils, 1, 1, nK0], dtype: 'complex64' })) as Dataclass as T
  }
}

registerMr2('KNoise', (fields) => new KNoise(fields.data))
