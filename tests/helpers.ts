import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before } from 'node:test'
import { Complex, Generator, Tensor, destroy, init, tensor } from '../src/index.ts'
import type { DType, InitOptions, Shape, TensorLike } from '../src/index.ts'
import type { LinearOperator } from '../src/operators/index.ts'

/** The backend of the tests: the GPU, or with `MR2_BACKEND=cpu` the CPU backend, on `MR2_THREADS` threads if that is set. */
export const backendOptions = (): InitOptions => ({
  backend: process.env.MR2_BACKEND as InitOptions['backend'],
  threads: process.env.MR2_THREADS === undefined ? undefined : Number(process.env.MR2_THREADS),
})

/** Initialise the backend for the tests of a file and release it afterwards. */
export function useGPU(): void {
  before(async () => void (await init(backendOptions())))
  after(() => destroy())
}

/** Assert that `actual` has the values of `expected` up to `atol + rtol * |expected|`. */
export async function assertClose(actual: Tensor, expected: TensorLike, rtol = 1e-4, atol = 1e-5): Promise<void> {
  const want = expected instanceof Tensor ? expected : tensor(expected, { dtype: actual.dtype })
  assert.deepEqual([...actual.shape], [...want.shape], 'shape')
  assert.equal(actual.dtype, want.dtype, 'dtype')
  const [a, b] = [await actual.data(), await want.data()]
  for (let i = 0; i < a.length; i++) {
    if (!(Math.abs(a[i] - b[i]) <= atol + rtol * Math.abs(b[i]))) {
      assert.fail(`element ${i}: ${a[i]} != ${b[i]}\nactual   ${Array.from(a.slice(0, 16))}\nexpected ${Array.from(b.slice(0, 16))}`)
    }
  }
}

export const c = (re: number, im = 0): Complex => new Complex(re, im)

/**
 * Reference values written by `tests/fixtures/<name>.py` with the Python package.
 *
 * Regenerate with `python tests/fixtures/<name>.py`, which needs the `mr2` Python package installed.
 */
export function loadFixture(name: string): Record<string, Tensor> {
  const raw = JSON.parse(readFileSync(new URL(`./fixtures/${name}.json`, import.meta.url), 'utf8')) as Record<
    string,
    { shape: number[]; dtype: DType; data: number[] }
  >
  return Object.fromEntries(
    Object.entries(raw).map(([key, { shape, dtype, data }]) => {
      const values = dtype === 'float32' || dtype === 'complex64' ? Float32Array.from(data) : Int32Array.from(data)
      return [key, tensor(values, { shape, dtype })]
    }),
  )
}

/** Assert `<A u, v> == <u, A^H v>` for random `u` and `v`, and that the shapes of domain and range are as given. */
export async function assertAdjoint(operator: LinearOperator, domain: Shape, range: Shape, dtype: DType = 'complex64'): Promise<void> {
  const rng = new Generator(0)
  const u = rng.randn(domain, dtype)
  const v = rng.randn(range, dtype)
  const forward = operator.forward(u)
  const adjoint = operator.adjoint(v)
  assert.deepEqual([...forward.shape], [...range], 'shape of forward')
  assert.deepEqual([...adjoint.shape], [...domain], 'shape of adjoint')
  await assertClose(forward.vdot(v).cast('complex64'), u.vdot(adjoint).cast('complex64'), 1e-3, 1e-3)
}
