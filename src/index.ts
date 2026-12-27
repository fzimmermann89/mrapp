/**
 * `mr2`: MR image reconstruction and signal models on WebGPU, or on the CPU as WebAssembly.
 *
 * The tensor library is exported at the top level, the other modules as namespaces. `await init()` once before
 * creating tensors.
 */

/** Start and stop the backend, and its WebGPU device. */
export { destroy, getDevice, init } from './backend/device.ts'
export type { InitOptions } from './backend/device.ts'
/** The backend: device, memory statistics, synchronisation and kernel dispatch. */
export * as backend from './backend/device.ts'
/** Reconstruction algorithms: optimizers, coil sensitivity estimation, density compensation and others. */
export * as algorithms from './algorithms/index.ts'
/** Data containers such as k-space data, image data and trajectories, and file readers. */
export * as data from './data/index.ts'
/** Neural network building blocks. */
export * as nn from './nn/index.ts'
/** Linear and non-linear operators, signal models and functionals. */
export * as operators from './operators/index.ts'
/** Numerical phantoms. */
export * as phantoms from './phantoms/index.ts'
/** The tensor library: `Tensor`, its operations, automatic differentiation and linear algebra. */
export * from './tensor/index.ts'
/** Utilities: filters, slice profiles, summaries of values and unit conversion. */
export * as utils from './utils/index.ts'
