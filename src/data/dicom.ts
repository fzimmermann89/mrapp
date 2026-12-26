/** Writing of DICOM files: the elements of an MR image as a Part 10 file in Explicit VR Little Endian. */

/** SOP class UID of the Enhanced MR Image Storage, the class of MR images with several frames. */
const ENHANCED_MR_IMAGE_STORAGE = '1.2.840.10008.5.1.4.1.1.4.1'
/** UID of the transfer syntax Explicit VR Little Endian. */
const EXPLICIT_VR_LITTLE_ENDIAN = '1.2.840.10008.1.2.1'
/** UID that identifies this implementation in the file meta information. */
const IMPLEMENTATION_CLASS_UID = '2.25.221938497360371459882644781437215860014'

/** Tag and value representation of the elements that can be written. */
const DICTIONARY = {
  FileMetaInformationGroupLength: [0x00020000, 'UL'],
  FileMetaInformationVersion: [0x00020001, 'OB'],
  MediaStorageSOPClassUID: [0x00020002, 'UI'],
  MediaStorageSOPInstanceUID: [0x00020003, 'UI'],
  TransferSyntaxUID: [0x00020010, 'UI'],
  ImplementationClassUID: [0x00020012, 'UI'],
  ImplementationVersionName: [0x00020013, 'SH'],
  SpecificCharacterSet: [0x00080005, 'CS'],
  SOPClassUID: [0x00080016, 'UI'],
  SOPInstanceUID: [0x00080018, 'UI'],
  SeriesDate: [0x00080021, 'DA'],
  SeriesTime: [0x00080031, 'TM'],
  Modality: [0x00080060, 'CS'],
  StudyDescription: [0x00081030, 'LO'],
  SeriesDescription: [0x0008103e, 'LO'],
  PatientName: [0x00100010, 'PN'],
  PatientID: [0x00100020, 'LO'],
  PatientSex: [0x00100040, 'CS'],
  MRAcquisitionType: [0x00180023, 'CS'],
  SliceThickness: [0x00180050, 'DS'],
  RepetitionTime: [0x00180080, 'DS'],
  EchoTime: [0x00180081, 'DS'],
  InversionTime: [0x00180082, 'DS'],
  ProtocolName: [0x00181030, 'LO'],
  FlipAngle: [0x00181314, 'DS'],
  PatientPosition: [0x00185100, 'CS'],
  MRTimingAndRelatedParametersSequence: [0x00189112, 'SQ'],
  MREchoSequence: [0x00189114, 'SQ'],
  SeriesInstanceUID: [0x0020000e, 'UI'],
  ImagePositionPatient: [0x00200032, 'DS'],
  ImageOrientationPatient: [0x00200037, 'DS'],
  PlanePositionSequence: [0x00209113, 'SQ'],
  PlaneOrientationSequence: [0x00209116, 'SQ'],
  SamplesPerPixel: [0x00280002, 'US'],
  PhotometricInterpretation: [0x00280004, 'CS'],
  NumberOfFrames: [0x00280008, 'IS'],
  Rows: [0x00280010, 'US'],
  Columns: [0x00280011, 'US'],
  PixelSpacing: [0x00280030, 'DS'],
  BitsAllocated: [0x00280100, 'US'],
  BitsStored: [0x00280101, 'US'],
  HighBit: [0x00280102, 'US'],
  PixelRepresentation: [0x00280103, 'US'],
  RescaleIntercept: [0x00281052, 'DS'],
  RescaleSlope: [0x00281053, 'DS'],
  RescaleType: [0x00281054, 'LO'],
  PixelMeasuresSequence: [0x00289110, 'SQ'],
  PixelValueTransformationSequence: [0x00289145, 'SQ'],
  PerFrameFunctionalGroupsSequence: [0x52009230, 'SQ'],
  PixelData: [0x7fe00010, 'OW'],
} as const

/** Value of an element: text, numbers, the items of a sequence, or binary data. */
export type DicomValue = string | number | readonly number[] | readonly Dataset[] | Uint8Array | Uint16Array

/** A DICOM data set: values by the keyword of their element. */
export type Dataset = { [K in keyof typeof DICTIONARY]?: DicomValue }

/** The bytes of all parts, one after the other. */
const concatenate = (parts: Uint8Array[]): Uint8Array => {
  const result = new Uint8Array(parts.reduce((n, part) => n + part.length, 0))
  parts.reduce((offset, part) => (result.set(part, offset), offset + part.length), 0)
  return result
}

/** Unsigned integers of 2 or 4 bytes each in the byte order of the host, which has to be little endian. */
const integers = (values: number[], bytes: 2 | 4): Uint8Array => new Uint8Array((bytes === 2 ? Uint16Array : Uint32Array).from(values).buffer)

/** A number as decimal string of at most 16 characters. */
function decimalString(value: number): string {
  let text = String(value)
  for (let digits = 16; text.length > 16; digits--) text = String(Number(value.toPrecision(digits)))
  return text
}

/** Encode the value of an element with the value representation `vr`, padded to an even length. */
function encodeValue(vr: string, value: DicomValue): Uint8Array {
  if (vr === 'SQ') return concatenate((value as Dataset[]).map(encodeDataset).flatMap((item) => [integers([0xfffe, 0xe000], 2), integers([item.length], 4), item]))
  if (value instanceof Uint8Array || value instanceof Uint16Array) return new Uint8Array(value.buffer, value.byteOffset, value.byteLength)
  const values = [value].flat() as (string | number)[]
  if (vr === 'US' || vr === 'UL') return integers(values as number[], vr === 'US' ? 2 : 4)
  const text = values.map((v) => (vr === 'DS' ? decimalString(v as number) : String(v))).join('\\')
  const bytes = new TextEncoder().encode(text)
  return concatenate([bytes, Uint8Array.of(vr === 'UI' ? 0 : 0x20).subarray(0, bytes.length % 2)])
}

/**
 * Encode the elements of a data set in the order of their tags, in Explicit VR Little Endian.
 *
 * @param dataset - Values by the keyword of their element. Several values of an element are given as a list;
 *   sequences as a list of data sets, which are written with explicit lengths.
 * @returns The encoded elements.
 */
export function encodeDataset(dataset: Dataset): Uint8Array {
  const elements = (Object.entries(dataset) as [keyof typeof DICTIONARY, DicomValue][])
    .map(([keyword, value]) => [...DICTIONARY[keyword], value] as const)
    .sort(([a], [b]) => a - b)
    .map(([tag, vr, value]) => {
      const data = encodeValue(vr, value)
      const head = [integers([tag >>> 16, tag & 0xffff], 2), Uint8Array.from(vr, (char) => char.charCodeAt(0))]
      const length = ['OB', 'OW', 'SQ'].includes(vr) ? [integers([0], 2), integers([data.length], 4)] : [integers([data.length], 2)]
      return concatenate([...head, ...length, data])
    })
  return concatenate(elements)
}

/**
 * Generate a new unique identifier.
 *
 * @returns UID `2.25.<n>` with the decimal value `n` of a random UUID.
 */
export const generateUid = (): string => `2.25.${BigInt(`0x${crypto.randomUUID().replaceAll('-', '')}`)}`

/**
 * Encode a data set as DICOM file.
 *
 * The file starts with the preamble of 128 zero bytes, `DICM` and the file meta information, which names the
 * `SOPInstanceUID` of the data set. The data set is written in Explicit VR Little Endian with text in UTF-8, as
 * Enhanced MR Image Storage.
 *
 * @param dataset - The data set, which has to hold a `SOPInstanceUID`.
 * @returns The content of the file.
 */
export function encodeDicom(dataset: Dataset): Uint8Array {
  const meta = encodeDataset({
    FileMetaInformationVersion: Uint8Array.of(0, 1),
    MediaStorageSOPClassUID: ENHANCED_MR_IMAGE_STORAGE,
    MediaStorageSOPInstanceUID: dataset.SOPInstanceUID,
    TransferSyntaxUID: EXPLICIT_VR_LITTLE_ENDIAN,
    ImplementationClassUID: IMPLEMENTATION_CLASS_UID,
    ImplementationVersionName: 'MR2',
  })
  const prefix = Uint8Array.from('\0'.repeat(128) + 'DICM', (char) => char.charCodeAt(0))
  return concatenate([prefix, encodeDataset({ FileMetaInformationGroupLength: meta.length }), meta, encodeDataset({ SpecificCharacterSet: 'ISO_IR 192', SOPClassUID: ENHANCED_MR_IMAGE_STORAGE, ...dataset })])
}
