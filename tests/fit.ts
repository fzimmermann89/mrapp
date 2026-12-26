/**
 * Parameter mapping end to end: dictionary matching and L-BFGS fits of signal models to noisy phantom data.
 *
 * The cases are those of `fixtures/fit.py`. With `dataDir`, the folder written by `fixtures/fit.py --write`, the
 * same data are fitted and the maps are also compared with those of the Python package.
 */
import { existsSync, readFileSync } from 'node:fs'
import * as mr2 from '../src/index.ts'

const { lbfgs } = mr2.algorithms
const { AveragingOp, ConstraintsOp, DictionaryMatchOp, MagnitudeOp, models } = mr2.operators
const { MSE } = mr2.operators.functionals
type Tensor = mr2.Tensor

const NOMINAL_FLIP_ANGLE = (5 * Math.PI) / 180

interface Case {
  truth: Tensor[]
  data: Tensor
  solve: (data: Tensor) => Promise<Tensor[]>
}

/** Coordinates `u` along x and `v` along y in [0, 1], each of shape `(n, n)`. */
function grid(n: number): [u: Tensor, v: Tensor] {
  const line = mr2.linspace(0, 1, n)
  return [line.expand([n, n]), line.unsqueeze(-1).expand([n, n])]
}

/** `signal` with complex Gaussian noise of standard deviation `sigma` in the real and in the imaginary part. */
const noisy = (signal: Tensor, sigma: number, seed: number): Tensor =>
  signal.add(new mr2.Generator(seed).randn(signal.shape, 'complex64').mul(sigma * Math.SQRT2))

const phase = (m0: Tensor, turns: Tensor): Tensor => mr2.complexFrom(m0.mul(turns.mul(2 * Math.PI).cos()), m0.mul(turns.mul(2 * Math.PI).sin()))

/** Cardiac fingerprinting with the sliding window average of the reconstruction: 3 images per block. */
function cmrfModel(): mr2.operators.Operator<Tensor[]> {
  const windows = Array.from({ length: 45 }, (_, i) => Array.from({ length: 20 }, (_, k) => 47 * Math.floor(i / 3) + 10 * (i % 3) + k))
  return new AveragingOp(0, windows).compose(new models.CardiacFingerprinting())
}

/** Keys of the dictionary: M0, T1 and T2. `quick` takes steps that are 8 times larger. */
function cmrfKeys(quick: boolean): Tensor[] {
  const coarse = quick ? 8 : 1
  return [mr2.tensor(1), mr2.arange(0.05, 2, 0.01 * coarse).unsqueeze(-1), mr2.arange(0.006, 0.2, 0.002 * coarse).unsqueeze(0)]
}

/** T1 from an inversion recovery: dictionary match of the signed data, then a magnitude fit with bounds on T1. */
function t1(size: number): Case {
  const [u, v] = grid(size)
  const truth = [u.add(0.5), v.mul(2.2).add(0.3)]
  const model = new models.InversionRecovery(mr2.linspace(0.05, 4, 12))
  const solve = async (data: Tensor): Promise<Tensor[]> => {
    const dictionary = await new DictionaryMatchOp(model, { indexOfScalingParameter: 0 }).append(mr2.ones([1]), mr2.linspace(0.1, 3, 100))
    const start = dictionary.forward(data.real())
    const constraints = new ConstraintsOp([[null, null], [0.05, 4]])
    const functional = new MSE({ target: data.abs(), divideByN: false }).compose(new MagnitudeOp()).compose(model).compose(constraints)
    return constraints.forward(...(await lbfgs(functional, constraints.invert(...start))))
  }
  return { truth, data: mr2.tidy(() => noisy(model.forward(truth[0], truth[1]), 0.02, 1)), solve }
}

/** T2* and a complex M0 from a multi echo acquisition. */
function t2star(size: number): Case {
  const [u, v] = grid(size)
  const truth = [phase(u.add(0.5), v), v.mul(0.05).add(0.01)]
  const model = new models.MonoExponentialDecay(mr2.linspace(0.002, 0.04, 8))
  const solve = async (data: Tensor): Promise<Tensor[]> => {
    const constraints = new ConstraintsOp([[null, null], [0.001, 0.2]])
    const functional = new MSE({ target: data, divideByN: false }).compose(model).compose(constraints)
    const start = [data.select(0, 0), mr2.full(data.shape.slice(1), 0.03)]
    return constraints.forward(...(await lbfgs(functional, constraints.invert(...start))))
  }
  return { truth, data: mr2.tidy(() => noisy(model.forward(truth[0], truth[1]), 0.02, 2)), solve }
}

/** M0, T1 and flip angle from a continuous gradient echo acquisition after an inversion. */
function transient(size: number): Case {
  const [u, v] = grid(size)
  const truth = [u.add(0.5), v.mul(1.7).add(0.3), u.mul(0.4).add(0.8).mul(NOMINAL_FLIP_ANGLE)]
  const model = new models.TransientSteadyStateWithPreparation(mr2.linspace(0, 3, 40), 0.005, { m0ScalingPreparation: -1, delayAfterPreparation: 0.02 })
  const solve = async (data: Tensor): Promise<Tensor[]> => {
    const constraints = new ConstraintsOp([[null, null], [0.05, 3], [NOMINAL_FLIP_ANGLE * 0.5, NOMINAL_FLIP_ANGLE * 1.5]])
    const functional = new MSE({ target: data, divideByN: false }).compose(new MagnitudeOp()).compose(model).compose(constraints)
    const first = data.select(0, 0)
    const start = [first, mr2.onesLike(first), mr2.full(first.shape, NOMINAL_FLIP_ANGLE)]
    return constraints.forward(...(await lbfgs(functional, constraints.invert(...start))))
  }
  return { truth, data: mr2.tidy(() => noisy(model.forward(truth[0], truth[1], truth[2]), 0.01, 3).abs()), solve }
}

/** B0 shift and relative B1 from a WASABI spectrum. */
function wasabi(size: number): Case {
  const [u, v] = grid(size)
  const truth = [u.mul(80).sub(40), v.mul(0.4).add(0.8), u.mul(v).mul(0.4).add(0.8), v.mul(0.5).add(1.5)]
  const offsets = mr2.linspace(-240, 240, 31)
  const model = new models.WASABI(offsets)
  const solve = async (data: Tensor): Promise<Tensor[]> => {
    // the sigmoid also scales the shift in Hz to the order of the other parameters
    const constraints = new ConstraintsOp([[-300, 300], [0.3, 2], [null, null], [0, 5]])
    const functional = new MSE({ target: data, divideByN: false }).compose(model).compose(constraints)
    const ones = mr2.ones(data.shape.slice(1))
    // the offset of the smallest signal
    const b0Start = offsets.indexSelect(0, data.argmin(0).flatten()).reshape(ones.shape)
    return constraints.forward(...(await lbfgs(functional, constraints.invert(b0Start, ones, ones, ones.mul(2)))))
  }
  return { truth, data: mr2.tidy(() => noisy(model.forward(truth[0], truth[1], truth[2], truth[3]), 0.01, 4).real()), solve }
}

/** M0, T1 and T2, which vary along both directions so that no row or column of a map is constant. */
function cmrfTruth(size: number): Tensor[] {
  const [u, v] = grid(size)
  return [phase(u.add(0.5), v), u.add(v).mul(0.8).add(0.2), u.sub(v).add(1).mul(0.08).add(0.02)]
}

/** Cardiac fingerprinting: M0, T1 and T2 by matching with a dictionary of 195 x 97 entries, in a slice of half the size. */
function cmrfMatch(size: number, quick = false): Case {
  const truth = cmrfTruth(size / 2)
  const solve = async (data: Tensor): Promise<Tensor[]> =>
    (await new DictionaryMatchOp(cmrfModel(), { indexOfScalingParameter: 0 }).append(...cmrfKeys(quick))).forward(data)
  return { truth, data: mr2.tidy(() => noisy(cmrfModel().forward(...truth), 0.002, 5)), solve }
}

/** Cardiac fingerprinting: the dictionary match refined by a fit of the EPG model, in a slice of a quarter of the size. */
function cmrfFit(size: number, quick = false): Case {
  const truth = cmrfTruth(size / 4)
  const solve = async (data: Tensor): Promise<Tensor[]> => {
    const model = cmrfModel()
    const dictionary = await new DictionaryMatchOp(model, { indexOfScalingParameter: 0 }).append(...cmrfKeys(quick))
    const start = dictionary.forward(data)
    const constraints = new ConstraintsOp([[null, null], [0.02, 3], [0.002, 0.5]])
    const functional = new MSE({ target: data, divideByN: false }).compose(model).compose(constraints)
    const maxIterations = quick ? 2 : 10
    return constraints.forward(...(await lbfgs(functional, constraints.invert(...start), { maxIterations, maxEvaluations: maxIterations + 2 })))
  }
  return { truth, data: mr2.tidy(() => noisy(cmrfModel().forward(...truth), 0.002, 6)), solve }
}

export const cases: Record<string, (size: number, quick?: boolean) => Case> = { t1, t2star, transient, wasabi, cmrf_match: cmrfMatch, cmrf_fit: cmrfFit }

/** Median and mean over the voxels of `|a - b| / mean(|b|)`. */
async function errors(a: Tensor, b: Tensor): Promise<[median: number, mean: number]> {
  const difference = Array.from(await a.sub(b).abs().div(b.abs().mean()).data()).sort((x, y) => x - y)
  return [difference[difference.length >> 1], difference.reduce((x, y) => x + y, 0) / difference.length]
}

const round = (x: number): number => Number(x.toPrecision(3))

export interface FitSettings {
  /** Edge length of the image; cardiac fingerprinting is matched in a slice of half and fitted in one of a quarter of it. */
  size?: number
  only?: string[]
  repeats?: number
  /** Folder written by `fixtures/fit.py --write` with the data to fit and the maps of the Python package. */
  dataDir?: string
  /** The version of the tests: a coarse dictionary and two iterations for the fit of cardiac fingerprinting. */
  quick?: boolean
}

/**
 * Time and accuracy of each case on the backend in use: seconds of the fastest of `repeats` runs, peak memory of
 * the tensors including the pool of free buffers, and the median and mean error of each map relative to the mean
 * of the ground truth (`medianError0`, ...) and, with `dataDir`, relative to the map of the Python package
 * (`medianVsPython0`, ...).
 */
export async function fit({ size = 256, only = Object.keys(cases), repeats = 3, dataDir, quick = false }: FitSettings = {}): Promise<Record<string, number | string>[]> {
  const rows: Record<string, number | string>[] = []
  for (const name of only) {
    const { truth, data: generated, solve } = cases[name](size, quick)
    const read = (file: string, like: Tensor): Tensor | undefined => {
      const path = `${dataDir}/${name}_${file}.bin`
      if (!dataDir || !existsSync(path)) return undefined
      const bytes = readFileSync(path)
      return mr2.tensor(new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4).slice(), { shape: like.shape, dtype: like.dtype })
    }
    const data = read('data', generated) ?? generated
    await data.sum().item()
    let seconds = Infinity
    let maps: Tensor[] = []
    let peakBytes = 0
    for (let repeat = 0; repeat < repeats; repeat++) {
      maps.forEach((map) => map.dispose())
      mr2.backend.statistics(true)
      const start = performance.now()
      maps = await solve(data)
      await Promise.all(maps.map((map) => map.data()))
      seconds = Math.min(seconds, (performance.now() - start) / 1000)
      peakBytes = Math.max(peakBytes, mr2.backend.statistics().peakBytes)
    }
    const row: Record<string, number | string> = { case: name, voxels: truth[0].size, seconds: round(seconds), peakMemoryMB: Math.round(peakBytes / 2 ** 20) }
    for (const [k, map] of maps.entries()) {
      ;[row[`medianError${k}`], row[`meanError${k}`]] = (await errors(map, truth[k])).map(round)
      const reference = read(`map${k}`, truth[k])
      if (reference) [row[`medianVsPython${k}`], row[`meanVsPython${k}`]] = (await errors(map, reference)).map(round)
    }
    rows.push(row)
  }
  return rows
}
