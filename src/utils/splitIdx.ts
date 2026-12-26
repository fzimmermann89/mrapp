import type { Tensor } from '../tensor/index.ts'

/**
 * Split the 1D indices `idx` into blocks of `blocksize` points, of which `overlap` are shared by neighbouring blocks.
 *
 * With `cyclic` the last block is filled up with points from the start, e.g. for cyclic cardiac motion:
 *
 *     idx:     1 2 3 4 5 6 7 8 9      blocksize 5, overlap 3, cyclic
 *     block 0: 0 0 0 0 0
 *     block 1:     1 1 1 1 1
 *     block 2:         2 2 2 2 2
 *     block 3: 3 3         3 3 3
 *
 * @param idx - 1D indices to be split into blocks.
 * @param blocksize - Number of points per block.
 * @param overlap - Number of points overlapping between blocks. Zero means no overlap.
 * @param cyclic - Whether the last block is filled up with points from the first block.
 * @returns 2D indices to split data into blocks, of shape `(block, index)`. Points at the end that do not fill a block
 *   are left out.
 * @throws If `idx` is not 1D, if the overlap is not smaller than the number of points per block, or if no block fits.
 */
export function splitIdx(idx: Tensor, blocksize: number, overlap = 0, cyclic = false): Tensor {
  if (idx.rank !== 1) throw new Error('idx should be a 1D vector.')
  if (overlap >= blocksize) throw new Error('Overlap has to be smaller than the number of points in a block.')
  const step = blocksize - overlap
  const n = idx.shape[0]
  // cyclic splitting fills up the last block with points from the beginning
  const length = cyclic ? n + Math.min(step, blocksize - 1) : n
  const blocks = Math.floor((length - blocksize) / step) + 1
  if (blocks < 1) throw new Error(`A block of ${blocksize} points does not fit into ${length} indices.`)
  const positions = Int32Array.from({ length: blocks * blocksize }, (_, i) => (Math.floor(i / blocksize) * step + (i % blocksize)) % n)
  return idx.indexSelect(0, positions).reshape([blocks, blocksize])
}
