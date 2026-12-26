/**
 * Queue of kernel jobs and the threads that run them.
 *
 * A job is a record in a ring in the shared memory: the number of the kernel, the number of parts it is split in
 * and the arguments. The main thread only writes records, which never blocks it, and waits asynchronously when
 * values are read back. Each thread of the pool claims the next part of the first unfinished job, so jobs run in
 * the order they were queued and their parts in parallel. Without shared memory there are no threads, and a job
 * runs at once on the caller's thread.
 */
import { asInts } from './memory.ts'
import type { Block } from './memory.ts'
import { WASM } from './wasm.ts'

/** Integers of a job record. The first eight belong to the queue: kernel, parts, finished parts. */
export const JOB_INTS = 128
const JOB_HEADER = 8
/** Number of job records in the ring, a power of two. */
const RING = 1024
/** Control words: queued and finished jobs, the claim `job << 12 | part`, the job count `sync` waits for, a counter of such waits, and flags. */
const [TAIL, DONE, CLAIM, WANT, SYNC, FAILED, STOP] = [0, 1, 2, 3, 4, 5, 6]
/** Integers reserved for the control words. */
const CONTROL_INTS = 16
/** Bytes of scratch memory per thread. */
const SCRATCH_BYTES = 1 << 16
/** Number of times a thread looks at a word before it sleeps. */
const SPIN = 4000

/** An exported kernel: computes part `part` of `parts` of the job whose record is at the address `job`. */
type Kernel = (job: number, part: number, parts: number) => void
/** What the queue uses of a Web Worker or a worker thread of Node. */
interface WorkerLike {
  postMessage(message: unknown): void
  terminate(): unknown
}

/** Index of the control words in the memory, in integers. */
let control = 0
/** Index of the first job record, in integers from `control`. */
let ring = 0
/** Number of jobs queued so far, modulo 2^32. */
let tail = 0
/** Names of the exported kernels; the position is the number of the kernel in a job record. */
let names: string[] = []
/** The kernels on the caller's thread, used when there is no pool. */
let inline: Kernel[] | undefined
/** The threads of the pool. */
let workers: WorkerLike[] = []
/** Message of the first thread that failed, which the next `sync` throws. */
let failure: string | undefined
/** The control words in shared memory, if there is a pool. */
let waitable: Int32Array | undefined
/** Number of threads of the pool. Zero if the kernels run on the caller's thread. */
export let threads = 0

/** Bytes at the start of the memory that the queue and `count` threads need after the `base` of the module. */
export const reserved = (base: number, count: number): number => base + 4 * CONTROL_INTS + 4 * JOB_INTS * RING + SCRATCH_BYTES * (count + 1)

/** The module with its memory import declared as not shared, for memories that cannot be shared with threads. */
function unshared(binary: Uint8Array): Uint8Array {
  const out = binary.slice()
  const leb = (at: number): [value: number, next: number] => {
    let [value, shift] = [0, 0]
    for (; out[at] & 0x80; shift += 7) value |= (out[at++] & 0x7f) << shift
    return [value | (out[at] << shift), at + 1]
  }
  let at = 8
  while (out[at] !== 2) at = leb(at + 1)[0] + leb(at + 1)[1]
  let [imports, next] = leb(leb(at + 1)[1])
  for (; imports > 0; imports--) {
    for (let name = 0; name < 2; name++) next = leb(next)[0] + leb(next)[1]
    if (out[next] === 2) out[next + 1] &= ~2
    // any other import is a function with the index of its type
    next = leb(next + 1)[1]
  }
  return out
}

/** Body of a thread of the pool. It is turned into source text, so it must not use anything outside of itself. */
function threadMain(): void {
  type Message = { module: WebAssembly.Module; memory: WebAssembly.Memory; control: number; ring: number; scratch: number; thread: number; names: string[]; constants: number[] }
  const scope = globalThis as unknown as { onmessage?: (event: { data: Message }) => void; postMessage?: (message: string) => void; process?: { getBuiltinModule(name: string): { parentPort: { on(type: string, listener: (message: Message) => void): void; postMessage(message: string): void } } } }
  const port = scope.postMessage ? undefined : scope.process!.getBuiltinModule('node:worker_threads').parentPort
  const report = (message: string): void => (port ? port.postMessage(message) : scope.postMessage!(message))
  const start = ({ module, memory, control, ring, scratch, thread, names, constants }: Message): void => {
    const [TAIL, DONE, CLAIM, WANT, SYNC, FAILED, STOP, JOB_INTS, RING, SPIN] = constants
    const exports = new WebAssembly.Instance(module, { env: { memory, abort: () => report('abort') } }).exports as Record<string, (...args: number[]) => void>
    exports.setScratch(scratch, thread)
    const kernels = names.map((name) => exports[name])
    const ints = new Int32Array(memory.buffer, control)
    /** Sleep until word `k` differs from `value`, after looking at it for a short while. */
    const wait = (k: number, value: number): void => {
      for (let spin = 0; spin < SPIN; spin++) if (Atomics.load(ints, k) !== value) return
      Atomics.wait(ints, k, value)
    }
    for (;;) {
      const claim = Atomics.load(ints, CLAIM)
      const job = claim >>> 12
      const queued = Atomics.load(ints, TAIL)
      if (Atomics.load(ints, STOP)) return
      if (job === (queued & 0xfffff)) {
        wait(TAIL, queued)
        continue
      }
      const at = ring + (job & (RING - 1)) * JOB_INTS
      const parts = ints[at + 1]
      if ((claim & 0xfff) >= parts) {
        wait(CLAIM, claim)
        continue
      }
      if (Atomics.compareExchange(ints, CLAIM, claim, claim + 1) !== claim) continue
      try {
        kernels[ints[at]](control + (at << 2), claim & 0xfff, parts)
      } catch (error) {
        Atomics.store(ints, FAILED, 1)
        report(String(error))
      }
      if (Atomics.add(ints, at + 2, 1) + 1 === parts) {
        Atomics.store(ints, CLAIM, ((job + 1) & 0xfffff) << 12)
        Atomics.notify(ints, CLAIM)
        if (Atomics.add(ints, DONE, 1) + 1 === Atomics.load(ints, WANT)) {
          Atomics.add(ints, SYNC, 1)
          Atomics.notify(ints, SYNC)
        }
      }
    }
  }
  if (port) port.on('message', start)
  else scope.onmessage = (event) => start(event.data)
}

/** Start a thread from the source text of its body, as a Web Worker or a worker thread of Node. */
async function spawn(source: string, onMessage: (message: string) => void): Promise<WorkerLike> {
  if (typeof Worker !== 'undefined') {
    const web = globalThis as unknown as { URL: { createObjectURL(blob: object): string; revokeObjectURL(url: string): void }; Blob: new (parts: string[], options: { type: string }) => object }
    const url = web.URL.createObjectURL(new web.Blob([source], { type: 'text/javascript' }))
    const worker = new Worker(url)
    web.URL.revokeObjectURL(url)
    worker.onmessage = (event) => onMessage(event.data as string)
    return worker
  }
  const { Worker: NodeWorker } = await import('node:worker_threads')
  const worker = new NodeWorker(source, { eval: true })
  worker.on('message', onMessage)
  worker.unref()
  return worker
}

/** Bytes of the WebAssembly module. */
function binary(): Uint8Array {
  return Uint8Array.from(atob(WASM), (c) => c.charCodeAt(0))
}

/** Whether memory can be shared with threads here: always under Node, in browsers only for cross-origin isolated pages. */
export const canShare = (): boolean => typeof SharedArrayBuffer !== 'undefined' && (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated !== false

/**
 * Instantiate the kernels on `memory`, whose first bytes up to `reserved(base, count)` are free, and start `count`
 * threads. With zero threads the kernels run on the caller's thread.
 */
export async function start(memory: WebAssembly.Memory, base: number, count: number): Promise<void> {
  const shared = memory.buffer instanceof ArrayBuffer === false
  const module = await WebAssembly.compile(shared ? binary() : unshared(binary()))
  names = WebAssembly.Module.exports(module)
    .filter((entry) => entry.kind === 'function' && entry.name !== 'setScratch')
    .map((entry) => entry.name)
  control = base >> 2
  ring = CONTROL_INTS
  tail = 0
  threads = count
  failure = undefined
  const scratch = (k: number): number => base + 4 * CONTROL_INTS + 4 * JOB_INTS * RING + SCRATCH_BYTES * k
  if (count === 0) {
    const exports = new WebAssembly.Instance(module, { env: { memory, abort: () => void (failure ??= 'abort') } }).exports as Record<string, Kernel>
    ;(exports.setScratch as unknown as (pointer: number, thread: number) => void)(scratch(0), 0)
    inline = names.map((name) => exports[name])
    return
  }
  inline = undefined
  waitable = new Int32Array(memory.buffer, base, CONTROL_INTS)
  const source = `(${threadMain.toString()})()`
  const constants = [TAIL, DONE, CLAIM, WANT, SYNC, FAILED, STOP, JOB_INTS, RING, SPIN]
  workers = await Promise.all(Array.from({ length: count }, () => spawn(source, (message) => void (failure ??= message))))
  workers.forEach((worker, k) => worker.postMessage({ module, memory, control: base, ring, scratch: scratch(k + 1), thread: k, names, constants }))
}

/** Stop the threads of the pool. Queued jobs that have not started are dropped. */
export function stop(): void {
  if (waitable) {
    Atomics.store(waitable, STOP, 1)
    Atomics.notify(waitable, TAIL)
    Atomics.notify(waitable, CLAIM)
  }
  // threads leave their loop on their own; terminating them as well frees them if they are inside a kernel
  for (const worker of workers) (setTimeout(() => worker.terminate(), 100) as { unref?: () => void }).unref?.()
  workers = []
  waitable = inline = undefined
  threads = 0
}

/** Number of jobs queued so far. */
export const queued = (): number => tail

/** Number of jobs that are finished. */
export const finished = (): number => (waitable ? Atomics.load(waitable, DONE) : tail)

/**
 * Index into `asInts()` of the arguments of a new job of `kernel` that uses `blocks`. The caller writes the
 * arguments from index `JOB_HEADER` on and then calls `submit`.
 */
export function open(kernel: string, blocks: Block[]): number {
  const id = names.indexOf(kernel)
  if (id < 0) throw new Error(`The kernels were built without '${kernel}'`)
  if (waitable) {
    // the ring is full: wait for the oldest job, which the threads are working on. The main thread of a browser
    // may not sleep, so it looks again at once; under Node the threads have the rest of the ring to work on meanwhile
    while (((tail - Atomics.load(waitable, DONE)) | 0) >= RING) if (typeof Worker === 'undefined') Atomics.wait(waitable, DONE, (tail - RING) | 0, 1)
  }
  for (const block of blocks) block.job = (tail + 1) | 0
  const at = control + ring + (waitable ? tail & (RING - 1) : 0) * JOB_INTS
  asInts().fill(0, at, at + JOB_INTS)
  asInts()[at] = id
  return at
}

/** Number of parts that a job is split in if `wanted` parts are worth it. */
export const parts = (wanted: number): number => (inline ? 1 : Math.max(1, Math.min(wanted, 4 * threads, 4095)))

/** Number of threads that run the parts of a job, each of which may need work memory of its own: `THREAD` of the kernels counts them. */
export const runners = (): number => Math.max(1, threads)

/** Queue the job that `open` returned, split in `parts`. */
export function submit(at: number, count: number): void {
  tail = (tail + 1) | 0
  if (inline) {
    inline[asInts()[at]](at << 2, 0, 1)
    return
  }
  asInts()[at + 1] = parts(count)
  Atomics.store(waitable!, TAIL, tail)
  Atomics.notify(waitable!, TAIL, asInts()[at + 1])
}

/** Job counts that calls of `sync` wait for, in rising order. */
const awaited: number[] = []
/** Whether `target` jobs are finished. */
const reached = (target: number): boolean => !waitable || ((Atomics.load(waitable, DONE) - target) | 0) >= 0

/** Resolves when all jobs queued so far are finished. */
export async function sync(): Promise<void> {
  const target = tail
  awaited.push(target)
  // a pending timer keeps Node alive, which neither the threads nor `waitAsync` do
  const alive = setInterval(() => {}, 1 << 30)
  while (!reached(target)) {
    // the threads wake the waiting calls when the first count that is still open is reached. The counter of wake-ups
    // is read first, so that a wake-up after it ends the wait at once, and a count that is reached right after it
    // was stored is not waited for: its thread may have compared with the count that was stored before
    const seen = Atomics.load(waitable!, SYNC)
    const next = awaited.find((count) => !reached(count)) ?? target
    Atomics.store(waitable!, WANT, next)
    if (reached(next)) continue
    const waitAsync = (Atomics as { waitAsync?: (array: Int32Array, index: number, value: number, timeout: number) => { value: unknown } }).waitAsync
    if (waitAsync) await waitAsync(waitable!, SYNC, seen, 100).value
    else await new Promise((resolve) => setTimeout(resolve, 0))
  }
  // the flag of a failed kernel is seen at once, the message of its thread arrives as a task of its own
  for (let turn = 0; waitable && Atomics.load(waitable, FAILED) && !failure && turn < 50; turn++) await new Promise((resolve) => setTimeout(resolve, 1))
  clearInterval(alive)
  awaited.splice(awaited.indexOf(target), 1)
  if (failure || (waitable && Atomics.load(waitable, FAILED))) {
    const message = failure ?? 'a kernel failed'
    failure = undefined
    if (waitable) Atomics.store(waitable, FAILED, 0)
    throw new Error(`cpu backend: ${message}`)
  }
}

export { JOB_HEADER }
