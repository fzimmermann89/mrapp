/** Siemens VB and VD Twix measurements. */
import { isImageAcquisition } from './acqFilters.ts'
import { AcqFlags, PatientPosition } from './enums.ts'
import type { IsmrmrdHeader, SequenceParametersType } from './ismrmrd/IsmrmrdHeader.ts'
import type { IsmrmrdAcquisitions } from './ismrmrd/readIsmrmrd.ts'
import { makeHeader } from './ismrmrdHeader.ts'

/** Names of the protocol buffers that are read. */
const PROTOCOL_BUFFERS = ['Config', 'Dicom', 'Meas', 'MeasYaps', 'Phoenix']

/** Bits in the Siemens measurement data header (MDH) evaluation mask. */
const FLAGS = (
  [
    [1, 'ACQ_IS_RTFEEDBACK_DATA'],
    [1, 'ACQ_IS_NAVIGATION_DATA'],
    [2, 'ACQ_IS_HPFEEDBACK_DATA'],
    [10, 'ACQ_IS_SURFACECOILCORRECTIONSCAN_DATA'],
    [11, 'ACQ_LAST_IN_REPETITION'],
    [11, 'ACQ_LAST_IN_MEASUREMENT'],
    [14, 'ACQ_IS_PHASE_STABILIZATION_REFERENCE'],
    [15, 'ACQ_IS_PHASE_STABILIZATION'],
    [21, 'ACQ_IS_PHASECORR_DATA'],
    [23, 'ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING'],
    [24, 'ACQ_IS_REVERSE'],
    [25, 'ACQ_IS_NOISE_MEASUREMENT'],
    [28, 'ACQ_FIRST_IN_SLICE'],
    [29, 'ACQ_LAST_IN_SLICE'],
    [46, 'ACQ_LAST_IN_MEASUREMENT'],
    [51, 'ACQ_IS_DUMMYSCAN_DATA'],
  ] as const
).map(([bit, flag]) => [1n << BigInt(bit), AcqFlags[flag]])

/** Sizes and byte offsets for Siemens measurement and channel headers. */
interface TwixLayout {
  /** Size of the header of a scan in bytes, 0 if there is none. */
  scanHeader: number
  /** Size of the header in front of the samples of each channel, in bytes. */
  channelHeader: number
  /** Offset of the evaluation mask in the header of a scan. */
  mask: number
  /** Offset of the ICE program parameters in the header of a scan. */
  ice: number
  /** Offset of the slice position and the orientation quaternion in the header of a scan. */
  position: number
}

// VB stores the measurement header in each channel. VD has a separate scan header.
/** Layout of VB measurements. */
const VB: TwixLayout = { scanHeader: 0, channelHeader: 128, mask: 20, ice: 80, position: 96 }
/** Layout of VD measurements. */
const VD: TwixLayout = { scanHeader: 192, channelHeader: 32, mask: 40, ice: 128, position: 100 }

// Only read scalar XProtocol fields needed in addition to the ASCCONV block.
const XPROTOCOL =
  /<Param(?:String|Long|Double)\."(ManufacturersModelName|SoftwareVersions|tPatientName|tPatientPosition|tProtocolName|iNoOfFourierColumns|iPEFTLength|i3DFTLength|ImageColumns|ImageLines|flReadoutOSFactor|PhaseOversampling|lEchoSpacing|ucSequenceType)">\s*\{\s*(?:<Precision>\s+\d+\s+)?("[^"]*"|[^\s{}]+)\s*\}/g
/** An assignment `name = value` of the ASCCONV block. */
const ASCCONV = /^[ \t]*([\w.[\]]+)[ \t]*=[ \t]*("[^\r\n]*"|\S+)/gm
/** Sequence type names by the value of `ucSequenceType`. */
const SEQUENCE_TYPES: Record<number, string> = { 1: 'Flash', 2: 'SSFP', 4: 'EPI', 8: 'TurboSpinEcho', 16: 'ChemicalShiftImaging', 32: 'FID' }
/** Trajectory types by the value of `sKSpace.ucTrajectory`. */
const TRAJECTORIES: Record<number, 'cartesian' | 'radial' | 'spiral'> = { 1: 'cartesian', 2: 'radial', 4: 'spiral' }

/** Protocol parameters by name, as text. */
type Params = Record<string, string>

/** The value without surrounding double quotes. */
const unquote = (value: string): string => value.replace(/^"+|"+$/g, '')

/** The protocol parameter `key`; throws if it is missing. */
const required = (params: Params, key: string): string => {
  if (!(key in params)) throw new Error(`Missing Twix protocol parameter '${key}'.`)
  return params[key]
}

/**
 * Read ASCCONV assignments and selected XProtocol scalars.
 *
 * `buffers` are the decoded measurement buffers keyed by Siemens buffer name. MeasYaps takes precedence for
 * ASCCONV assignments and Dicom for scanner strings. Returns the protocol parameters as strings, with array
 * indices retained in the keys.
 *
 * @param buffers - Text of the protocol buffers by name.
 * @returns The protocol parameters.
 */
export function parseProtocol(buffers: Record<string, string>): Params {
  const params: Params = {}
  for (const name of ['Meas', 'Phoenix', 'MeasYaps']) {
    const text = buffers[name] ?? ''
    const begin = text.indexOf('### ASCCONV BEGIN')
    const assignments = begin < 0 ? text : text.slice(begin + 17).split('### ASCCONV END')[0]
    for (const [, key, value] of assignments.matchAll(ASCCONV)) params[key] = unquote(value)
  }
  for (const name of ['Meas', 'Config', 'Dicom']) {
    for (const [, key, value] of (buffers[name] ?? '').matchAll(XPROTOCOL)) if (unquote(value)) params[key] = unquote(value)
  }
  return params
}

/**
 * Convert Siemens sequence parameters to ISMRMRD units, times in ms and flip angles in degrees.
 *
 * Only the first `lContrasts` echo times describe the acquisition. Later entries can contain scanner defaults.
 *
 * @param params - Protocol parameters from `parseProtocol`.
 * @returns The sequence parameters of an ISMRMRD header.
 */
export function sequenceParameters(params: Params): SequenceParametersType {
  /** Collect positive array entries in index order, optionally limiting the number of indices. */
  const values = (key: string, count = Infinity): number[] => {
    const pattern = new RegExp(`^${key}\\[(\\d+)\\]$`)
    const entries = Object.entries(params).flatMap(([field, value]) => {
      const index = field.match(pattern)?.[1]
      return index !== undefined && Number(value) > 0 && Number(index) < count ? [[Number(index), Number(value)]] : []
    })
    return entries.sort((a, b) => a[0] - b[0]).map(([, value]) => value)
  }
  const spacing = Number(params['sFastImaging.lEchoSpacing'] ?? 0) || Number(params.lEchoSpacing ?? 0)
  return {
    TR: values('alTR').map((tr) => tr / 1000),
    TE: values('alTE', Number(params.lContrasts ?? 1)).map((te) => te / 1000),
    TI: values('alTI').map((ti) => ti / 1000),
    flipAngle_deg: values('adFlipAngleDegree'),
    echo_spacing: spacing > 0 ? [spacing / 1000] : [],
    sequence_type: SEQUENCE_TYPES[Number(params.ucSequenceType ?? 0)],
    diffusion: [],
  }
}

/**
 * Build the ISMRMRD header for one Twix measurement.
 *
 * `params` are the protocol fields from `parseProtocol`. The acquisition `image` is a representative imaging
 * readout providing the sample count, coil count, measurement identifier and encoding centers. The header
 * describes the scanner protocol; a custom Pulseq sequence may require different reconstruction dimensions or a
 * different trajectory type.
 *
 * @param params - Protocol parameters from `parseProtocol`.
 * @param acquisitions - The acquisitions of the measurement.
 * @param image - Index of a representative imaging acquisition.
 * @returns The ISMRMRD header.
 * @throws If a required protocol parameter is missing.
 */
export function twixHeader(params: Params, acquisitions: IsmrmrdAcquisitions, image: number): IsmrmrdHeader {
  const base = Number(required(params, 'sKSpace.lBaseResolution'))
  const lines = Number(required(params, 'sKSpace.lPhaseEncodingLines'))
  const fov = ['ReadoutFOV', 'PhaseFOV', 'Thickness'].map((key) => Number(required(params, `sSliceArray.asSlice[0].d${key}`)))
  const frequency = Number(required(params, 'sTXSPEC.asNucleusInfo[0].lFrequency'))
  if (base <= 0) throw new Error('Twix base resolution must be positive.')
  let [partitions, encodedZ, reconZ, sliceOs] = [1, 1, 1, 1]
  if (Number(params['sKSpace.ucDimension'] ?? 2) === 4) {
    partitions = Number(params['sKSpace.lPartitions'] ?? 1)
    encodedZ = Number(params.i3DFTLength ?? partitions)
    reconZ = Number(params['sKSpace.lImagesPerSlab'] ?? partitions)
    sliceOs += Number(params['sKSpace.dSliceOversamplingForDialog'] ?? 0)
  }
  const samples = Number(params.iNoOfFourierColumns ?? acquisitions.number_of_samples[image])
  const readoutOs = Number(params.flReadoutOSFactor ?? samples / base)
  const phaseOs = 1 + Number(params.PhaseOversampling ?? params['sKSpace.dPhaseOversamplingForDialog'] ?? 0)
  const header = makeHeader({
    system: { systemVendor: 'Siemens', systemModel: params.ManufacturersModelName, receiverChannels: acquisitions.active_channels[image], coilLabel: [] },
    frequencyHz: frequency,
    matrix: [Number(params.ImageColumns ?? base), Number(params.ImageLines ?? lines), reconZ],
    fovMm: fov,
    encodingMatrix: [samples, Number(params.iPEFTLength ?? lines), encodedZ],
    encodingFovMm: [fov[0] * readoutOs, fov[1] * phaseOs, fov[2] * sliceOs],
    encodingCounts: [lines, partitions],
    centers: [acquisitions.idx.user[8 * image + 5], acquisitions.idx.user[8 * image + 6]],
  })
  const position = params.tPatientPosition as PatientPosition
  header.subjectInformation = { patientName: params.tPatientName }
  header.measurementInformation = {
    patientPosition: position in PatientPosition && position !== 'OTHER' ? position : 'HFS',
    measurementID: String(acquisitions.measurement_uid[image]),
    protocolName: params.tProtocolName,
    measurementDependency: [],
  }
  header.sequenceParameters = sequenceParameters(params)
  const encoding = header.encoding[0]
  encoding.echoTrainLength = Math.max(1, Number(params['sFastImaging.lTurboFactor'] ?? 1), Number(params['sFastImaging.lEPIFactor'] ?? 1))
  encoding.trajectory = TRAJECTORIES[Number(params['sKSpace.ucTrajectory'] ?? 0)] ?? 'other'
  return header
}

/**
 * Locate a VB measurement or a VD RAID entry.
 *
 * `index` is the zero-based measurement index; negative values count from the end. Returns the header layout,
 * the byte offsets of the first protocol buffer, of the scans and of their exclusive end, and the number of
 * protocol buffers.
 *
 * @param view - Content of the file.
 * @param index - Index of the measurement.
 * @returns Layout, offset of the protocol buffers, offset of the scans, end of the scans, number of buffers.
 * @throws A `RangeError` if the measurement does not exist.
 */
export function measurementBounds(view: DataView, index: number): [layout: TwixLayout, buffers: number, offset: number, end: number, count: number] {
  let end = view.byteLength
  let [length, count] = [view.getUint32(0, true), view.getUint32(4, true)]
  const layout = length ? VB : VD
  let start = 0
  if (layout === VB) {
    if (index !== 0 && index !== -1) throw new RangeError('VB Twix files contain a single measurement.')
  } else {
    if (!(count >= 1 && count <= 64 && index >= -count && index < count)) {
      throw new RangeError(`Invalid Twix measurement ${index} for ${count} RAID entries.`)
    }
    const entry = 8 + ((index + count) % count) * 152 + 8
    start = Number(view.getBigUint64(entry, true))
    const size = Number(view.getBigUint64(entry + 8, true))
    if (start + size > end || size < 8) throw new Error('Invalid Twix RAID entry.')
    end = start + size
    ;[length, count] = [view.getUint32(start, true), view.getUint32(start + 4, true)]
  }
  if (length < 8 || start + length > end) throw new Error('Invalid Twix protocol length.')
  return [layout, start + 8, start + length, end, count]
}

/**
 * Yield the name, data offset and length of each recognized protocol buffer.
 *
 * @param view - Content of the file.
 * @param offset - Offset of the first protocol buffer.
 * @param end - Offset at which the protocol buffers end.
 * @param count - Number of protocol buffers.
 */
export function* protocolBuffers(view: DataView, offset: number, end: number, count: number): Generator<[name: string, start: number, size: number]> {
  const bytes = new Uint8Array(view.buffer, view.byteOffset, view.byteLength)
  for (let k = 0; k < count; k++) {
    const stop = bytes.subarray(offset, offset + Math.min(33, end - offset)).indexOf(0)
    if (stop < 0 || offset + stop + 5 > end) throw new Error('Invalid Twix protocol buffer name.')
    const name = String.fromCharCode(...bytes.subarray(offset, offset + stop))
    const start = offset + stop + 5
    const size = view.getUint32(start - 4, true)
    offset = start + size
    if (offset > end) throw new Error('Invalid Twix protocol buffer size.')
    if (PROTOCOL_BUFFERS.includes(name)) yield [name, start, size]
  }
}

/**
 * Check whether the content is a Siemens Twix file, by a recognized protocol buffer and without reading its
 * payload.
 *
 * @param bytes - Content of the file, of which only the beginning is inspected.
 * @returns Whether the content is a VB or VD Twix file.
 */
export function isTwixFile(bytes: Uint8Array): boolean {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  try {
    const [, buffers, offset, , count] = measurementBounds(view, 0)
    return !protocolBuffers(view, buffers, offset, count).next().done
  } catch {
    return false
  }
}

/** Acquisitions with `length` zeroed headers. */
function emptyAcquisitions(length: number): IsmrmrdAcquisitions {
  const [u16, u32, f32] = [(n = 1) => new Uint16Array(n * length), (n = 1) => new Uint32Array(n * length), (n = 1) => new Float32Array(n * length)]
  const counters = ['kspace_encode_step_1', 'kspace_encode_step_2', 'average', 'slice', 'contrast', 'phase', 'repetition', 'set', 'segment'] as const
  return {
    length,
    version: u16().fill(1),
    flags: new BigUint64Array(length),
    measurement_uid: u32(),
    scan_counter: u32(),
    acquisition_time_stamp: u32(),
    physiology_time_stamp: u32(3),
    number_of_samples: u16(),
    available_channels: u16(),
    active_channels: u16(),
    channel_mask: new BigUint64Array(16 * length),
    discard_pre: u16(),
    discard_post: u16(),
    center_sample: u16(),
    encoding_space_ref: u16(),
    trajectory_dimensions: u16(),
    sample_time_us: f32(),
    position: f32(3),
    read_dir: f32(3),
    phase_dir: f32(3),
    slice_dir: f32(3),
    patient_table_position: f32(3),
    idx: { ...(Object.fromEntries(counters.map((name) => [name, u16()])) as Record<(typeof counters)[number], Uint16Array>), user: u16(8) },
    user_int: new Int32Array(8 * length),
    user_float: f32(8),
    data: new Array<Float32Array>(length),
    traj: Array.from({ length }, () => new Float32Array(0)),
  }
}

/**
 * Map the Siemens scan header at `start` and its evaluation mask to the ISMRMRD counters, flags and geometry of
 * acquisition `i`.
 */
function acquisitionHeader(
  acq: IsmrmrdAcquisitions,
  i: number,
  view: DataView,
  start: number,
  layout: TwixLayout,
  mask: bigint,
  samples: number,
  channels: number,
  dwellUs: number,
): void {
  const u16 = (offset: number, count: number): number[] => Array.from({ length: count }, (_, k) => view.getUint16(start + offset + 2 * k, true))
  const maskOffset = layout.mask
  acq.measurement_uid[i] = view.getUint32(start + 4, true)
  acq.scan_counter[i] = view.getUint32(start + 8, true)
  acq.acquisition_time_stamp[i] = view.getUint32(start + 12, true)
  acq.physiology_time_stamp[3 * i] = view.getUint32(start + 16, true)
  acq.number_of_samples[i] = samples
  acq.active_channels[i] = acq.available_channels[i] = channels
  acq.sample_time_us[i] = dwellUs
  for (const [bit, flag] of FLAGS) if (mask & bit) acq.flags[i] |= flag
  if (mask & (1n << 22n) && !(mask & (1n << 23n))) acq.flags[i] |= AcqFlags.ACQ_IS_PARALLEL_CALIBRATION
  const idx = acq.idx
  const counters = u16(maskOffset + 12, 14)
  const columns = [idx.kspace_encode_step_1, idx.average, idx.slice, idx.kspace_encode_step_2, idx.contrast, idx.phase, idx.repetition, idx.set, idx.segment]
  columns.forEach((column, k) => (column[i] = counters[k]))
  idx.user.set([...counters.slice(9), ...u16(maskOffset + 56, 2)], 8 * i)
  ;[acq.discard_pre[i], acq.discard_post[i], acq.center_sample[i]] = u16(maskOffset + 40, 3)
  if (acq.discard_pre[i] + acq.discard_post[i] >= samples) throw new Error('Twix discard counts leave no samples.')
  // Follow the Siemens converter's mapping of ICE parameters and time since RF.
  acq.user_int.set([...u16(layout.ice, 7), view.getUint32(start + maskOffset + 52, true)], 8 * i)
  if (layout === VD) acq.user_float.set(u16(144, 8), 8 * i)
  const [px, py, pz, ...quaternion] = Array.from({ length: 7 }, (_, k) => view.getFloat32(start + layout.position + 4 * k, true))
  acq.position.set([px, py, pz], 3 * i)
  // Siemens stores (w, x, y, z) with phase, read and slice as matrix columns.
  const norm = Math.hypot(...quaternion)
  const [w, x, y, z] = norm ? quaternion.map((q) => q / norm) : [1, 0, 0, 0]
  acq.phase_dir.set([x * x - y * y - z * z + w * w, 2 * (x * y + z * w), 2 * (x * z - y * w)], 3 * i)
  acq.read_dir.set([2 * (x * y - z * w), -x * x + y * y - z * z + w * w, 2 * (y * z + x * w)], 3 * i)
  acq.slice_dir.set([2 * (x * z + y * w), 2 * (y * z - x * w), -x * x - y * y + z * z + w * w], 3 * i)
  const table = layout === VB ? [0, 0, view.getUint16(start + 126, true)] : [0, 1, 2].map((k) => view.getInt32(start + 24 + 4 * k, true))
  acq.patient_table_position.set(table, 3 * i)
}

/** Return the noise dwell time in microseconds using the Siemens converter conventions. */
function noiseDwellUs(params: Params, samples: number, layout: TwixLayout): number {
  const protocol = params.tProtocolName
  if ((params.SoftwareVersions ?? '').includes('syngo MR XA') || protocol === 'AdjCoilSens') return 5
  if (protocol === 'AdjQuietCoilSens') return 4
  return layout === VB ? 1e6 / samples / 130 : Math.trunc(76800 / samples) / 10
}

/** Yield the offset, evaluation mask, numbers of samples and channels and the dwell time of each scan. */
function* iterHeaders(
  view: DataView,
  offset: number,
  end: number,
  layout: TwixLayout,
  params: Params,
): Generator<[start: number, mask: bigint, samples: number, channels: number, dwellUs: number]> {
  const dwell = Number(required(params, 'sRXSPEC.alDwellTime[0]')) / 1000
  const headerSize = layout.scanHeader || layout.channelHeader
  while (offset < end) {
    const start = offset
    if (end - start < headerSize) throw new Error('Truncated Twix scan header.')
    const length = view.getUint32(start, true) & 0x01ff_ffff
    const mask = view.getBigUint64(start + layout.mask, true)
    const [samples, channels] = [view.getUint16(start + layout.mask + 8, true), view.getUint16(start + layout.mask + 10, true)]
    if (mask & 1n) return // ACQEND can contain a dummy payload.
    offset = start + length
    if (length < headerSize || offset > end) throw new Error(`Invalid Twix scan length at offset ${start}.`)
    if (mask & (1n << 5n)) continue // Synchronization packet
    const expected = layout.scanHeader + channels * (layout.channelHeader + samples * 8)
    if (!samples || !channels || length !== expected) throw new Error(`Unsupported Twix channel layout at offset ${start}.`)
    yield [start, mask, samples, channels, mask & (1n << 25n) ? noiseDwellUs(params, samples, layout) : dwell]
  }
}

/**
 * Read a Siemens Twix measurement in acquisition order, including noise and reference scans.
 *
 * `bytes` is the content of a VB or VD .dat file with ASCCONV protocol parameters. `measurement` is the
 * zero-based measurement index; negative indices count from the end. Returns the ISMRMRD header, which can
 * contain the patient name from the scanner protocol, and the unfiltered acquisitions.
 *
 * Throws a `RangeError` if the selected measurement does not exist, and an `Error` if required protocol
 * parameters are missing or a scan has an unsupported layout.
 *
 * @param bytes - Content of the file.
 * @param measurement - Index of the measurement. Default -1, the last one.
 * @returns The ISMRMRD header and the acquisitions.
 */
export function readTwix(bytes: Uint8Array, measurement = -1): [header: IsmrmrdHeader, acquisitions: IsmrmrdAcquisitions] {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const [layout, first, offset, end, count] = measurementBounds(view, measurement)
  const latin1 = new TextDecoder('latin1')
  const buffers = Array.from(protocolBuffers(view, first, offset, count), ([name, start, size]) => [name, latin1.decode(bytes.subarray(start, start + size))])
  const params = parseProtocol(Object.fromEntries(buffers) as Record<string, string>)
  const scans = [...iterHeaders(view, offset, end, layout, params)]
  if (!scans.length) throw new Error('No acquisitions in Twix measurement.')
  const acquisitions = emptyAcquisitions(scans.length)
  scans.forEach(([start, mask, samples, channels, dwellUs], i) => {
    acquisitionHeader(acquisitions, i, view, start, layout, mask, samples, channels, dwellUs)
    const stride = layout.channelHeader + samples * 8
    const data = new Uint8Array(channels * samples * 8)
    for (let channel = 0; channel < channels; channel++) {
      const from = start + layout.scanHeader + channel * stride + layout.channelHeader
      data.set(bytes.subarray(from, from + samples * 8), channel * samples * 8)
    }
    acquisitions.data[i] = new Float32Array(data.buffer)
  })
  // Calibration readouts may have different lengths and encoding centers. Noise-only measurements still need a representative header.
  const image = Math.max(
    0,
    scans.findIndex((_, i) => isImageAcquisition({ flags: acquisitions.flags[i] })),
  )
  return [twixHeader(params, acquisitions, image), acquisitions]
}
