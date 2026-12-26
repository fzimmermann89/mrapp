import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import * as m from '../src/index.ts'
import { loadFixture, useGPU } from './helpers.ts'

const { full, tensor } = m
const { IData, IHeader, Rotation, SpatialDimension } = m.data

useGPU()

type Element = { vr: string; Value?: unknown[]; InlineBinary?: string }
type Json = Record<string, Element>

/** Read the elements of an Explicit VR Little Endian data set into the DICOM JSON model, as `to_json_dict` of pydicom. */
function decode(bytes: Uint8Array, offset = 0, end = bytes.length): Json {
  const view = new DataView(bytes.buffer, bytes.byteOffset)
  const text = (from: number, to: number): string => String.fromCharCode(...bytes.subarray(from, to)).replace(/[ \0]+$/, '')
  const elements: Json = {}
  while (offset < end) {
    const tag = [view.getUint16(offset, true), view.getUint16(offset + 2, true)].map((v) => v.toString(16).toUpperCase().padStart(4, '0')).join('')
    const vr = text(offset + 4, offset + 6)
    const long = ['OB', 'OW', 'SQ'].includes(vr)
    const start = offset + (long ? 12 : 8)
    offset = start + (long ? view.getUint32(offset + 8, true) : view.getUint16(offset + 6, true))
    if (vr === 'SQ') {
      const items: Json[] = []
      for (let item = start; item < offset; item += 8 + view.getUint32(item + 4, true)) {
        assert.equal(view.getUint32(item, true), 0xe000fffe, 'item tag')
        items.push(decode(bytes, item + 8, item + 8 + view.getUint32(item + 4, true)))
      }
      elements[tag] = { vr, Value: items }
    } else if (long) elements[tag] = { vr, InlineBinary: Buffer.from(bytes.subarray(start, offset)).toString('base64') }
    else if (vr === 'US') elements[tag] = { vr, Value: [view.getUint16(start, true)] }
    else if (vr === 'UL') elements[tag] = { vr, Value: [view.getUint32(start, true)] }
    else {
      const values = text(start, offset).split('\\')
      elements[tag] = { vr, Value: vr === 'DS' || vr === 'IS' ? values.map(Number) : vr === 'PN' ? values.map((Alphabetic) => ({ Alphabetic })) : values }
    }
  }
  return elements
}

/** Elements that differ between two writers: group length, instance and implementation identifiers. */
const UNIQUE = ['00020000', '00020003', '00020012', '00020013', '00080018', '0020000E']

function assertSameElements(actual: Json, expected: Json, pixelTolerance: number, path = ''): void {
  assert.deepEqual(Object.keys(actual), Object.keys(expected), `elements of ${path}`)
  for (const [tag, want] of Object.entries(expected)) {
    const got = actual[tag]
    assert.equal(got.vr, want.vr, `VR of ${path}${tag}`)
    if (UNIQUE.includes(tag)) continue
    if (want.vr === 'SQ') {
      assert.equal(got.Value!.length, want.Value!.length, `items of ${path}${tag}`)
      want.Value!.forEach((item, k) => assertSameElements(got.Value![k] as Json, item as Json, pixelTolerance, `${path}${tag}[${k}].`))
    } else if (want.vr === 'DS') {
      assert.equal(got.Value!.length, want.Value!.length, `multiplicity of ${path}${tag}`)
      ;(want.Value as number[]).forEach((v, k) => assert.ok(Math.abs((got.Value![k] as number) - v) <= 1e-4 + 1e-5 * Math.abs(v), `${path}${tag}: ${got.Value} != ${want.Value}`))
    } else if (want.vr === 'OW') {
      const [a, b] = [got, want].map((element) => Buffer.from(element.InlineBinary!, 'base64')).map((raw) => new Uint16Array(raw.buffer, raw.byteOffset, raw.length / 2))
      assert.equal(a.length, b.length, 'pixels')
      b.forEach((v, k) => assert.ok(Math.abs(a[k] - v) <= pixelTolerance, `pixel ${k}: ${a[k]} != ${v}`))
    } else assert.deepEqual(got, want, `${path}${tag}`)
  }
}

test('images are written as the DICOM files of Python', async () => {
  const data = loadFixture('dicom')
  const expected = JSON.parse(readFileSync(new URL('./fixtures/dicom_files.json', import.meta.url), 'utf8')) as Record<string, Json[]>
  const resolution = new SpatialDimension(3e-3, 1.5e-3, 1.1e-3)
  const datetime = new Date(2024, 2, 5, 14, 7, 9, 123)
  const along = (dim: number, ...values: number[]): m.Tensor => tensor(values).reshape([1, 1, 1, 1, 1, 1].with(dim, -1))
  const constant = (z: number, y: number, x: number): m.data.SpatialDimension<m.Tensor> => new SpatialDimension(z, y, x).map((v) => full([1, 1, 1, 1, 1], v))
  const headers = {
    single: new IHeader({ resolution, datetime }),
    volume: new IHeader({
      resolution,
      te: [0.0123],
      ti: [0.3],
      fa: [0.2],
      tr: [1.5],
      position: constant(0.01, -0.0321, 0.1),
      orientation: Rotation.fromRotvec(tensor([0.3, -0.5, 0.8]).reshape([1, 1, 1, 1, 1, 3])),
      patientTablePosition: constant(0.25, 0, 0.01),
      datetime,
    }),
    phases: new IHeader({
      resolution,
      te: along(1, 0.002, 0.004, 0.006),
      fa: along(0, 0.1, 0.2),
      tr: [0.01, 0.02],
      position: new SpatialDimension(along(0, 0.01, 0.02), along(1, 0, -0.03, 0.05), along(0, 0.1)),
      orientation: Rotation.fromRotvec(tensor([1, 0.2, -0.4, 0, 0, 0.7]).reshape([2, 1, 1, 1, 1, 1, 3])),
      datetime,
    }),
    coils: new IHeader({ resolution, datetime }),
    // two files, which share the normalisation
    files: new IHeader({ resolution, datetime }),
  }
  const options: Record<string, m.data.DicomOptions> = {
    volume: { seriesDescription: 'volume', referencePatientTablePosition: constant(0.2, 0, 0) },
    phases: { rescaleSlope: 0.5, rescaleIntercept: -2, normalizeData: false },
  }

  for (const [name, header] of Object.entries(headers)) {
    const files = await new IData(data[name], header).toDicom(options[name])
    assert.equal(files.length, expected[name].length, `files of ${name}`)
    files.forEach((file, index) => {
      assert.equal(String.fromCharCode(...file.subarray(0, 132)), '\0'.repeat(128) + 'DICM', 'preamble')
      const elements = decode(file, 132)
      const dataset = 144 + (elements['00020000'].Value![0] as number)
      assert.deepEqual([...file.subarray(dataset, dataset + 4)], [8, 0, 0x18, 0], 'group length')
      assert.match(elements['00080018'].Value![0] as string, /^2\.25\.[1-9]\d*$/)
      assert.deepEqual(elements['00020003'], elements['00080018'])
      // the magnitude of complex values may differ in the last bit
      assertSameElements(elements, expected[name][index], data[name].dtype === 'complex64' ? 1 : 0, `${name}[${index}].`)
    })
    assert.equal(new Set(files.map((file) => decode(file, 132)['00080018'].Value![0])).size, files.length, 'instances')
  }

  // values outside of the range of the pixels are clipped, with a warning
  const warnings: string[] = []
  const warn = console.warn
  console.warn = (message: string) => void warnings.push(message)
  const [clipped] = await new IData(tensor([0, 11, 65546, 18]).reshape([1, 1, 1, 2, 2]), headers.single).toDicom({ normalizeData: false, rescaleIntercept: 10 })
  console.warn = warn
  assert.match(warnings.join(), /clipped/)
  // (rows, columns) are (x, y)
  assert.deepEqual([...new Uint16Array(clipped.slice(-8).buffer)], [0, 65535, 1, 8])
})
