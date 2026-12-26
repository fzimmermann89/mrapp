import type * as Ort from 'onnxruntime-web'
import { backend, flush, getDevice, handBack, isNode, sync, threads, view } from '../backend/device.ts'
import type { Block } from '../backend/device.ts'
import { bytesOf, copy, tensor, tidy } from '../tensor/index.ts'
import type { DType } from '../tensor/index.ts'
import { Storage, Tensor } from '../tensor/tensor.ts'

/** The onnxruntime module. */
type Runtime = typeof Ort

/** Element types of onnxruntime that tensors have. */
const DTYPES: Partial<Record<string, DType>> = { float32: 'float32', int32: 'int32' }

/**
 * onnxruntime with its WebGPU provider on the device of the tensors, which makes the buffers of both usable by
 * the other.
 */
async function onDevice(): Promise<Runtime> {
  const ort = await import('onnxruntime-web/all')
  const device = getDevice()
  // the provider asks its adapter for a device: it gets the one of the tensors
  ort.env.webgpu.adapter = { limits: device.limits, features: device.features, info: device.adapterInfo, requestDevice: () => Promise.resolve(device) } as unknown as GPUAdapter
  // the few operators that run on the CPU do not need threads, which the bundle cannot start under Node
  ort.env.wasm.numThreads = 1
  if (isNode) {
    const [{ readFile }, { createRequire }] = await Promise.all([import('node:fs/promises'), import('node:module')])
    ort.env.wasm.wasmBinary = await readFile(createRequire(import.meta.url).resolve('onnxruntime-web/ort-wasm-simd-threaded.jsep.wasm'))
    // Dawn under Node does not write from shared memory, where onnxruntime keeps the weights: it gets a copy of
    // the written part, which typed arrays give in elements and buffers in bytes
    const write = device.queue.writeBuffer.bind(device.queue)
    device.queue.writeBuffer = (buffer, offset, data, dataOffset = 0, size) => {
      const [memory, base, length, element] = ArrayBuffer.isView(data) ? [data.buffer, data.byteOffset, data.byteLength, (data as Uint8Array).BYTES_PER_ELEMENT ?? 1] : [data, 0, data.byteLength, 1]
      if (!(memory instanceof SharedArrayBuffer)) return write(buffer, offset, data, dataOffset, size)
      const start = dataOffset * element
      return write(buffer, offset, new Uint8Array(memory, base + start, size === undefined ? length - start : size * element).slice())
    }
  }
  return ort
}

/**
 * onnxruntime on the CPU with the threads of the CPU backend: the native library under Node if it is installed,
 * else WebAssembly.
 */
async function onHost(): Promise<Runtime> {
  let ort: Runtime | undefined
  if (isNode) ort = (await import('onnxruntime-node').catch(() => undefined)) as Runtime | undefined
  ort ??= await import('onnxruntime-web')
  ort.env.wasm.numThreads = Math.max(1, threads())
  return ort
}

/** The loaded onnxruntime modules by backend. */
const runtimes: { gpu?: Promise<Runtime>; cpu?: Promise<Runtime> } = {}

/**
 * The onnxruntime module that runs the networks of the active backend, loaded on first use. Its `env` takes
 * settings before the first model is loaded, as the location of its WebAssembly files, `env.wasm.wasmPaths`.
 *
 * @returns The module: with the WebGPU provider on the GPU backend, on the CPU backend the native library under
 *   Node if `onnxruntime-node` is installed and otherwise WebAssembly.
 */
export function onnxruntime(): Promise<Runtime> {
  const key = backend()
  // a load that failed is tried again by the next call
  return (runtimes[key] ??= (key === 'gpu' ? onDevice() : onHost()).catch((error: unknown) => {
    delete runtimes[key]
    throw error
  }))
}

/** An ONNX file: a URL, under Node a file path, or the content of the file. */
export type OnnxSource = string | URL | ArrayBuffer | Uint8Array | Blob

/** The bytes of an ONNX file. */
async function read(source: OnnxSource): Promise<Uint8Array> {
  if (source instanceof Uint8Array) return source
  if (source instanceof ArrayBuffer) return new Uint8Array(source)
  if (source instanceof Blob) return new Uint8Array(await source.arrayBuffer())
  const remote = /^(https?|blob|data):/.test(String(source))
  if (!remote && isNode) {
    const { readFile } = await import('node:fs/promises')
    return readFile(source)
  }
  return new Uint8Array(await (await fetch(source)).arrayBuffer())
}

/**
 * A neural network read from an ONNX file and run by onnxruntime on the backend that is active when it is loaded.
 *
 * `forward` takes the inputs of the graph in their order and returns its outputs. On WebGPU, onnxruntime works on
 * the device of the tensors: it reads the buffer of an input and the buffer of its result becomes the output,
 * without a copy. On the CPU backend the values are copied into the memory of onnxruntime and back. No gradient
 * passes through a network.
 *
 * Shapes have to agree with those of the file: export with dynamic dimensions to run at any size.
 */
export class OnnxModel {
  /** Names of the inputs of the graph. */
  readonly inputs: readonly string[]
  /** Names of the outputs of the graph. */
  readonly outputs: readonly string[]
  /** The onnxruntime module that runs the model. */
  private readonly ort: Runtime
  /** The inference session of the model. */
  private readonly session: Ort.InferenceSession
  /** The results that tensors use in place. */
  private readonly results = new Set<Ort.Tensor>()

  /** Use `OnnxModel.load`. */
  private constructor(ort: Runtime, session: Ort.InferenceSession) {
    this.ort = ort
    this.session = session
    this.inputs = session.inputNames
    this.outputs = session.outputNames
  }

  /**
   * Read a model from a URL, a file path under Node, or the bytes of the file.
   *
   * @param source - The ONNX file.
   * @returns The model, which runs on the backend that is active during the call.
   * @throws On the GPU backend, if onnxruntime already runs on another WebGPU device than the tensors.
   */
  static async load(source: OnnxSource): Promise<OnnxModel> {
    const [ort, bytes] = await Promise.all([onnxruntime(), read(source)])
    if (backend() === 'cpu') return new OnnxModel(ort, await ort.InferenceSession.create(bytes, { intraOpNumThreads: Math.max(1, threads()) }))
    const session = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'], preferredOutputLocation: 'gpu-buffer' })
    if ((await ort.env.webgpu.device) !== getDevice()) throw new Error('onnxruntime keeps the WebGPU device of its first model and cannot run on the device of a later `init`')
    return new OnnxModel(ort, session)
  }

  /**
   * Free the model, and with it those of its results on the GPU that are still in use.
   *
   * @returns A promise that resolves when the session is released.
   */
  dispose(): Promise<void> {
    for (const y of this.results) {
      handBack(y.gpuBuffer)
      y.dispose()
    }
    this.results.clear()
    return this.session.release()
  }

  /**
   * Apply the network to the inputs of the graph and return its outputs.
   *
   * @param inputs - One float32 or int32 tensor for each input of the graph, in the order of `inputs`.
   * @returns The outputs of the graph in the order of `outputs`, without gradient.
   * @throws If the number of inputs differs from that of the graph, or an input or output has another element
   *   type than float32 or int32.
   */
  async forward(...inputs: Tensor[]): Promise<Tensor[]> {
    const { ort, session } = this
    if (inputs.length !== this.inputs.length) throw new Error(`The model has ${this.inputs.length} inputs (${this.inputs}), got ${inputs.length}`)
    inputs.forEach((x, k) => {
      if (!DTYPES[x.dtype]) throw new Error(`Input '${this.inputs[k]}' has the unsupported dtype ${x.dtype}`)
    })
    // onnxruntime reads the memory of a tensor as it is. Own handles hold it while the network runs
    const dense = tidy(() => inputs.map((x) => (x.isContiguous && x.offset === 0 ? x.detach() : copy(x.detach()))))
    const feed = async (x: Tensor): Promise<Ort.Tensor> => {
      const options = { dataType: x.dtype as 'float32', dims: x.shape }
      if (backend() === 'gpu') return ort.Tensor.fromGpuBuffer(x.storage.buffer as GPUBuffer, options)
      await sync()
      const bytes = view(x.storage.buffer as Block, 0, x.size * bytesOf(x.dtype))
      // a memory that is not shared moves when it grows, which other work may cause while the network runs
      const stable = bytes.buffer instanceof ArrayBuffer ? bytes.slice() : bytes
      return new ort.Tensor(options.dataType, new (x.dtype === 'int32' ? Int32Array : Float32Array)(stable.buffer as ArrayBuffer, stable.byteOffset, x.size), options.dims)
    }
    try {
      const feeds = await Promise.all(dense.map(feed))
      // the queued kernels that write the inputs are submitted before onnxruntime submits those that read them
      flush()
      const results = await session.run(Object.fromEntries(feeds.map((x, k) => [this.inputs[k], x])))
      const unsupported = this.outputs.find((name) => !DTYPES[results[name].type])
      if (unsupported) {
        Object.values(results).forEach((y) => y.dispose())
        throw new Error(`Output '${unsupported}' has the unsupported element type ${results[unsupported].type}`)
      }
      return this.outputs.map((name) => {
        const y = results[name]
        const dtype = DTYPES[y.type]!
        if (y.location !== 'gpu-buffer') {
          const copied = tensor(y.data as Float32Array, { shape: y.dims, dtype })
          y.dispose()
          return copied
        }
        // the buffer of the result is that of the tensor, and goes back to onnxruntime with it
        const buffer = y.gpuBuffer
        const free = (): void => {
          handBack(buffer)
          if (this.results.delete(y)) y.dispose()
        }
        this.results.add(y)
        return new Tensor(new Storage(buffer, free), y.dims, dtype)
      })
    } finally {
      dense.forEach((x) => x.dispose())
    }
  }
}
