import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { test } from 'node:test'
import { parseIsmrmrdHeader, parseXml, readIsmrmrd } from '../src/data/ismrmrd/index.ts'
import { isTwixFile, readTwix } from '../src/data/twix.ts'
import type { IsmrmrdFile } from '../src/data/ismrmrd/index.ts'

interface Summary {
  shape: number[]
  sum: number
  abs: number
  first: number[]
  last: number[]
}

interface Reference {
  group?: string
  header: unknown
  head: Record<string, string[][]>
  idx: Record<string, (number | number[])[]>
  data: Summary[]
  traj: Summary[]
}

const path = (name: string): string => fileURLToPath(new URL(`./fixtures/ismrmrd_${name}.h5`, import.meta.url))
const references = JSON.parse(readFileSync(new URL('./fixtures/ismrmrd.json', import.meta.url), 'utf8')) as Record<string, Reference>

/** The header without unset elements and empty lists and with bytes as numbers, as the reference stores it. */
function plain(value: unknown): unknown {
  if (value instanceof Uint8Array) return Array.from(value)
  if (Array.isArray(value)) return value.map(plain)
  if (typeof value !== 'object' || value === null) return value
  const entries = Object.entries(value).map(([key, child]) => [key, plain(child)] as const)
  return Object.fromEntries(entries.filter(([, child]) => child !== undefined && !(Array.isArray(child) && child.length === 0)))
}

function assertSummary(values: Float32Array, expected: Summary, what: string): void {
  const size = expected.shape.reduce((a, b) => a * b, 1) * (what === 'data' ? 2 : 1)
  assert.equal(values.length, size, `size of ${what}`)
  let [sum, abs] = [0, 0]
  for (const value of values) {
    sum += value
    abs += Math.abs(value)
  }
  assert.ok(Math.abs(sum - expected.sum) <= 1e-9 * expected.abs, `sum of ${what}`)
  assert.ok(Math.abs(abs - expected.abs) <= 1e-9 * expected.abs, `sum of magnitudes of ${what}`)
  assert.deepEqual(Array.from(values.slice(0, 4)), expected.first, `first values of ${what}`)
  assert.deepEqual(Array.from(values.slice(-4)), expected.last, `last values of ${what}`)
}

/** Compare everything that was read with the values of the Python package. Integers must be exact. */
function assertFile(file: Pick<IsmrmrdFile, 'header' | 'acquisitions'> & { dataset?: string }, expected: Reference): void {
  const acquisitions = file.acquisitions
  const length = expected.data.length
  assert.equal(file.dataset, expected.group)
  assert.equal(acquisitions.length, length)
  assert.deepEqual(plain(file.header), expected.header)
  for (const [name, rows] of Object.entries(expected.head)) {
    const values = acquisitions[name as 'flags' | 'position']
    assert.equal(values.length, rows.flat().length, name)
    rows.flat().forEach((value, i) => {
      if (typeof values[i] === 'bigint') assert.equal(String(values[i]), value, name)
      else assert.equal(values[i], Number(value), name)
    })
  }
  for (const [name, rows] of Object.entries(expected.idx)) {
    assert.deepEqual(Array.from(acquisitions.idx[name as 'user']), rows.flat(), name)
  }
  for (let i = 0; i < length; i++) {
    assert.deepEqual(expected.data[i].shape, [acquisitions.active_channels[i], acquisitions.number_of_samples[i]])
    assertSummary(acquisitions.data[i], expected.data[i], 'data')
    assertSummary(acquisitions.traj[i], expected.traj[i], 'traj')
  }
}

test('XML header parser', () => {
  const xml = `<?xml version="1.0" encoding="UTF-8"?>
<!-- written by a converter -->
<mrd:ismrmrdHeader xmlns:mrd="http://www.ismrm.org/ISMRMRD" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" note="a > b">
  <mrd:version>2</mrd:version>
  <mrd:subjectInformation><mrd:patientName>M&#252;ller &amp; S&#xF6;hne &lt;1&gt;</mrd:patientName><mrd:patientID>007</mrd:patientID></mrd:subjectInformation>
  <mrd:experimentalConditions><mrd:H1resonanceFrequency_Hz>63500000</mrd:H1resonanceFrequency_Hz></mrd:experimentalConditions>
  <mrd:encoding>
    <mrd:encodedSpace><mrd:matrixSize><mrd:x>32</mrd:x><mrd:y>16</mrd:y><mrd:z>1</mrd:z></mrd:matrixSize>
      <mrd:fieldOfView_mm><mrd:x>3e2</mrd:x><mrd:y>150.5</mrd:y><mrd:z>5</mrd:z></mrd:fieldOfView_mm></mrd:encodedSpace>
    <mrd:trajectory>radial</mrd:trajectory>
    <mrd:encodingLimits><mrd:slice><mrd:minimum>0</mrd:minimum><mrd:maximum>3</mrd:maximum><mrd:center>1</mrd:center></mrd:slice></mrd:encodingLimits>
  </mrd:encoding>
  <mrd:sequenceParameters><mrd:TE>1.5</mrd:TE><mrd:TE>3</mrd:TE><mrd:sequence_type/></mrd:sequenceParameters>
  <mrd:userParameters>
    <mrd:userParameterString><mrd:name>text</mrd:name><mrd:value><![CDATA[<raw> & 12]]></mrd:value></mrd:userParameterString>
  </mrd:userParameters>
  <vendor:extension xmlns:vendor="urn:vendor"><vendor:item id="1">1</vendor:item><vendor:item>two</vendor:item><vendor:single/></vendor:extension>
</mrd:ismrmrdHeader>
`
  assert.equal(parseXml(xml).children.at(-1)!.children[1].text, 'two')
  assert.deepEqual(parseIsmrmrdHeader(xml), {
    version: 2,
    subjectInformation: { patientName: 'Müller & Söhne <1>', patientID: '007' },
    experimentalConditions: { H1resonanceFrequency_Hz: 63500000 },
    encoding: [
      {
        encodedSpace: { matrixSize: { x: 32, y: 16, z: 1 }, fieldOfView_mm: { x: 300, y: 150.5, z: 5 } },
        trajectory: 'radial',
        encodingLimits: { slice: { minimum: 0, maximum: 3, center: 1 } },
      },
    ],
    sequenceParameters: { TR: [], TE: [1.5, 3], TI: [], flipAngle_deg: [], echo_spacing: [], diffusion: [], sequence_type: '' },
    userParameters: {
      userParameterLong: [],
      userParameterDouble: [],
      userParameterString: [{ name: 'text', value: '<raw> & 12' }],
      userParameterBase64: [],
    },
    waveformInformation: [],
    extension: { item: ['1', 'two'], single: '' },
  })
  for (const broken of ['<a><b></a>', '<a>', '<a></a><b/>', 'text', '<a></a></a>']) assert.throws(() => parseXml(broken), /Malformed XML/)
})

test('ISMRMRD files as read by the Python package', async () => {
  // Cartesian with noise, body coil and calibration scans and readouts of different length, written by the Python package
  const cartesian = await readIsmrmrd(path('cartesian'))
  assertFile(cartesian, references.cartesian)
  assert.deepEqual(new Set(cartesian.acquisitions.number_of_samples), new Set([16, 21]))
  assert.deepEqual(new Set(cartesian.acquisitions.active_channels), new Set([2, 3]))
  assert.equal(cartesian.header.encoding[0].encodedSpace.matrixSize.x, 16)
  assert.deepEqual(cartesian.header.sequenceParameters?.TR, [89.6])

  // radial with trajectory, compressed chunks with checksum, data stored as complex numbers as by the C library
  assertFile(await readIsmrmrd(path('radial')), references.radial)

  // newest file format, two dataset groups, all header fields set, acquisitions without trajectory
  const bytes = readFileSync(path('full'))
  assertFile(await readIsmrmrd(new Uint8Array(bytes), { dataset: 'measurement' }), references.full)
  assertFile(await readIsmrmrd(new Uint8Array(bytes).buffer, { dataset: -1 }), references.full)
  const calibration = await readIsmrmrd(new Blob([bytes]), { dataset: 0 })
  assertFile(calibration, references.calibration)
  assert.deepEqual(calibration.datasets, ['calibration', 'measurement'])
  await assert.rejects(readIsmrmrd(new Uint8Array(bytes)), /dataset dataset not found.*calibration, measurement/)
  await assert.rejects(readIsmrmrd(new Uint8Array(64)), /not an HDF5 file/)
  await assert.rejects(readIsmrmrd(path('missing')), /cannot be opened/)
})

test('Twix files as read by the Python package', () => {
  const twix = JSON.parse(readFileSync(new URL('./fixtures/twix.json', import.meta.url), 'utf8')) as Record<string, Reference>
  const read = (name: string, measurement?: number): Parameters<typeof assertFile>[0] => {
    const [header, acquisitions] = readTwix(readFileSync(new URL(`./fixtures/twix_${name}.dat`, import.meta.url)), measurement)
    return { header, acquisitions }
  }
  // VB with Meas, Dicom and an unknown protocol buffer: noise, calibration and imaging scans up to the end marker
  assertFile(read('vb'), twix.vb)
  assertFile(read('vb', 0), twix.vb)
  // VD with two RAID entries, the last one a 3D protocol with a synchronization packet and a reversed readout
  const vd = read('vd')
  assertFile(vd, twix.vd)
  assertFile(read('vd', 1), twix.vd)
  assertFile(read('vd', -2), twix.vd_first)
  assert.equal(vd.acquisitions.length, 3)
  assert.equal(vd.header.encoding[0].encodedSpace.matrixSize.z, 6)

  const bytes = readFileSync(new URL('./fixtures/twix_vb.dat', import.meta.url))
  assert.ok(isTwixFile(bytes))
  assert.ok(!isTwixFile(readFileSync(path('full'))))
  assert.throws(() => read('vd', 2), RangeError)
  assert.throws(() => read('vb', 1), RangeError)
  assert.throws(() => readTwix(bytes.subarray(0, bytes.length - 330)), /Invalid Twix scan length/)
  assert.throws(() => readTwix(Buffer.from(bytes.toString('latin1').replace('alDwellTime', 'xlDwellTime'), 'latin1')), /Missing Twix protocol parameter 'sRXSPEC/)
})
