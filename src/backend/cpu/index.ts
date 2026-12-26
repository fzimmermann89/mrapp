/**
 * CPU backend: the kernels as WebAssembly with 128 bit SIMD on a pool of threads.
 *
 * It offers what `../device.ts` needs of a backend. Tensors live in one WebAssembly memory, which is shared with
 * the threads where the platform allows it.
 */
import { fft, tables } from './fft.ts'
import { handlers, translated, upload } from './kernels.ts'
import type { Handler } from './kernels.ts'
import * as memory from './memory.ts'
import { nufft, polynomials } from './nufft.ts'
import { Block } from './memory.ts'
import * as queue from './queue.ts'
import { TRANSLATED } from './wasm.ts'

export { Block }
/** Options of the CPU backend. */
export interface CpuOptions {
  /** Number of threads. Defaults to half of the logical processors, at most 16. Zero runs the kernels on the calling thread. */
  threads?: number
  /** Bytes of released memory that are kept for tensors of the same size. */
  poolLimit?: number
}

/** Bytes that the data of the WebAssembly module may use at the start of the memory. */
const MODULE_BYTES = 1 << 16
/** The kernels that are written by hand, by the first part of their key. */
const kernels: Record<string, Handler> = { ...handlers, fft, nufft }
/** The kernel of each key that was run. */
const routes = new Map<string, Handler>()
/** The running backend. */
let session: { threads: number } | undefined

/** Start the backend. Threads need shared memory: without it, the kernels run on the calling thread. */
export async function init(options: CpuOptions = {}): Promise<void> {
  if (session) return
  const logical = (globalThis as { navigator?: { hardwareConcurrency?: number } }).navigator?.hardwareConcurrency ?? 1
  const threads = queue.canShare() ? (options.threads ?? Math.max(1, Math.min(16, logical >> 1))) : 0
  const reserved = queue.reserved(MODULE_BYTES, threads)
  await queue.start(memory.create(threads > 0, reserved, options.poolLimit), MODULE_BYTES, threads)
  session = { threads }
}

/** The running backend, a new object after each `init`, or undefined. */
export const active = (): { threads: number } | undefined => session

/** Stop the threads and drop the memory with all tensors in it. */
export function destroy(): void {
  queue.stop()
  memory.destroy()
  tables.clear()
  polynomials.clear()
  session = undefined
}

/** A block of at least `bytes` bytes, from the pool if it has one of the size. */
export const acquire = (bytes: number): Block => memory.acquire(bytes)
/** Return a block to the pool. */
export const release = (block: Block): void => memory.release(block)

export { upload }

/** The bytes of a block in the memory. They are those of the queued kernels after `sync`. */
export const view = (block: Block, byteOffset: number, bytes: number): Uint8Array => new Uint8Array(memory.asInts().buffer, block.pointer + byteOffset, bytes)

/** A copy of `bytes` bytes of a block from `byteOffset` on, once all queued kernels have run. */
export async function download(block: Block, byteOffset: number, bytes: number): Promise<ArrayBuffer> {
  await queue.sync()
  // a memory that is not shared moves when it grows, so nothing may run between the view and the copy
  return view(block, byteOffset, bytes).slice().buffer
}

/** Resolves when all queued kernels have run. */
export const sync = (): Promise<void> => queue.sync()

/**
 * Queue the kernel that the WebGPU backend runs as `key`: the kernel written for the first part of the key, or the
 * translation of the WGSL that was declared for the key.
 */
export function run(key: string, meta: Int32Array, blocks: Block[], count: number, work: number): void {
  let handler = routes.get(key)
  if (!handler) {
    handler = kernels[key.split(':', 1)[0]]
    const id = TRANSLATED[key]
    if (!handler && id !== undefined) handler = (_key, ...args) => translated(id, ...args)
    if (!handler) throw new Error(`not implemented on the cpu backend: ${key}`)
    routes.set(key, handler)
  }
  handler(key, meta, blocks, count, work)
  memory.counters.kernels++
}

/**
 * Bytes of the blocks of all tensors and of the pool, their peak, and the number of kernels run. `reset` starts the
 * peak and the count anew.
 */
export function statistics(reset: boolean): typeof memory.counters & { pooledBytes: number } {
  const result = { ...memory.counters, pooledBytes: memory.pooled() }
  if (reset) Object.assign(memory.counters, { peakBytes: memory.counters.allocatedBytes, kernels: 0 })
  return result
}
