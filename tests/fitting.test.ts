import assert from 'node:assert/strict'
import { test } from 'node:test'
import { fit } from './fit.ts'
import { useGPU } from './helpers.ts'

useGPU()

/**
 * The cases of `fit.ts` on images of 8 x 8 voxels with the data and maps of the Python package in
 * `fixtures/fit`, written by `PYTHONPATH=../src python tests/fixtures/fit.py cpu --size 8 --quick 1 --write tests/fixtures/fit`.
 */
test('dictionary matching and L-BFGS fits of signal models match the Python package and the ground truth', async () => {
  const rows = await fit({ size: 8, quick: true, repeats: 1, dataDir: new URL('./fixtures/fit', import.meta.url).pathname })
  // largest median error of a map relative to the mean of the ground truth; the dictionary of the tests is coarse
  const tolerance: Record<string, number> = { t1: 0.03, t2star: 0.06, transient: 0.03, wasabi: 0.1, cmrf_match: 0.2, cmrf_fit: 0.2 }
  assert.deepEqual(rows.map((row) => row.case), Object.keys(tolerance))
  for (const row of rows) {
    for (const [key, value] of Object.entries(row)) {
      if (key.startsWith('medianVsPython')) assert.ok((value as number) < 2e-3, `${row.case} ${key} ${value}`)
      if (key.startsWith('medianError')) assert.ok((value as number) < tolerance[row.case as string], `${row.case} ${key} ${value}`)
    }
  }
})
