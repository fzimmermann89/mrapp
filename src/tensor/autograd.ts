/** Reverse mode differentiation. */
import { isComplex, isFloating } from './dtype.ts'
import { add, cast, realPart } from './map.ts'
import { sum } from './reduce.ts'
import { Tensor, createdIn, noGrad, record, sizeOf, tidy, withGrad } from './tensor.ts'
import type { Shape } from './tensor.ts'
import { cat, narrow, ones, reshape, zeros } from './views.ts'

/** Sum `x` over the dimensions that were broadcast from `shape`. */
export function sumToShape(x: Tensor, shape: Shape): Tensor {
  if (x.rank === shape.length && x.shape.every((n, d) => n === shape[d])) return x
  const lead = x.rank - shape.length
  const dims = x.shape.map((_, d) => d).filter((d) => d < lead || (shape[d - lead] === 1 && x.shape[d] !== 1))
  return reshape(sum(x, dims, true), shape)
}

function matchInput(grad: Tensor, input: Tensor): Tensor {
  let g = sumToShape(grad, input.shape)
  if (isComplex(g.dtype) && !isComplex(input.dtype)) g = realPart(g)
  return cast(g, input.dtype)
}

/**
 * Cotangents of `inputs` given the cotangents `gradOutputs` of `outputs`.
 *
 * Follows the PyTorch convention for complex tensors: the gradient of a real loss with respect to `x` is
 * `dL/dRe(x) + i dL/dIm(x)`. With `createGraph` the result can be differentiated again. Without it, a cotangent
 * is disposed once it is used, and so is a tensor in `owned` once no vjp reads it any more, which bounds the
 * memory of the reverse pass.
 */
export function backward(
  outputs: Tensor[],
  inputs: Tensor[],
  gradOutputs: Tensor[],
  createGraph = false,
  owned?: ReadonlySet<Tensor>,
): (Tensor | undefined)[] {
  const stop = new Set(inputs)
  const order: Tensor[] = []
  const visited = new Set<Tensor>()
  const visit = (root: Tensor): void => {
    const stack: [Tensor, number][] = [[root, 0]]
    while (stack.length) {
      const top = stack.at(-1)!
      const [t, k] = top
      const parents = stop.has(t) ? [] : (t.node?.inputs ?? [])
      if (k === 0 && visited.has(t)) {
        stack.pop()
        continue
      }
      visited.add(t)
      if (k < parents.length) {
        top[1]++
        if (!visited.has(parents[k])) stack.push([parents[k], 0])
      } else {
        order.push(t)
        stack.pop()
      }
    }
  }
  outputs.forEach(visit)
  const grads = new Map<Tensor, Tensor>()
  const accumulate = (t: Tensor, g: Tensor): void => {
    const previous = grads.get(t)
    if (previous) grads.set(t, add(previous, g))
    // a vjp may return its argument: the stored cotangent is a handle of its own that can be disposed
    else grads.set(t, createGraph ? g : g.detach())
    if (!createGraph) previous?.dispose()
  }
  // the vjps that still read a tensor, with its own
  const readers = new Map<Tensor, number>()
  const release = (t: Tensor, change: number): void => {
    const left = (readers.get(t) ?? 0) + change
    readers.set(t, left)
    if (left === 0 && !createGraph && owned?.has(t) && !outputs.includes(t)) t.dispose()
  }
  for (const t of order) [t, ...(t.node?.reads.filter((read) => read !== t) ?? [])].forEach((read) => release(read, 1))
  return withGrad(createGraph, () => {
    outputs.forEach((y, k) => accumulate(y, gradOutputs[k]))
    for (const t of order.reverse()) {
      const g = grads.get(t)
      const node = t.node
      if (!node || stop.has(t)) continue
      // a node without cotangent does not run, but it reads nothing any more either
      if (g) {
        tidy(() => {
          node.vjp(g).forEach((cotangent, k) => {
            const input = node.inputs[k]
            if (cotangent && isFloating(input.dtype)) accumulate(input, matchInput(cotangent, input))
          })
          return node.inputs.map((input) => grads.get(input))
        })
      }
      ;[t, ...node.reads.filter((read) => read !== t)].forEach((read) => release(read, -1))
      if (!g || outputs.includes(t)) continue
      grads.delete(t)
      if (!createGraph) g.dispose()
    }
    const result = inputs.map((x) => grads.get(x))
    // what is left are the cotangents of the outputs and of tensors that are not asked for
    if (!createGraph) for (const g of grads.values()) if (!result.includes(g)) g.dispose()
    return result
  })
}

/** A tensor with the values of `x` that derivatives are taken with respect to. */
function leaf(x: Tensor): Tensor {
  const out = record(x.view(x.shape, x.strides, x.offset), [x], (g) => [g])
  out.requiresGrad = true
  return out
}

type Outputs = Tensor | Tensor[]
const list = (y: Outputs): Tensor[] => (Array.isArray(y) ? y : [y])

/** The outputs of a differentiated function cut off from their graph, whose tensors `owned` are disposed, unless the graph is kept. */
function settle(outputs: Tensor[], owned: ReadonlySet<Tensor>, createGraph: boolean): Tensor[] {
  if (createGraph) return outputs
  const detached = outputs.map((y) => y.detach())
  for (const tensor of owned) tensor.dispose()
  return detached
}

/**
 * Vector-Jacobian product: the outputs of `f` at `inputs` and the cotangents of `inputs` for the given
 * cotangents of the outputs, or those that a function returns for the outputs.
 */
export function vjp(
  f: (...inputs: Tensor[]) => Outputs,
  inputs: Tensor[],
  cotangents: Tensor[] | ((outputs: Tensor[]) => Tensor[]),
  createGraph = false,
): [outputs: Tensor[], grads: Tensor[]] {
  const leaves = inputs.map(leaf)
  const [outputs, owned] = createdIn(() => withGrad(true, () => list(f(...leaves))))
  const [seeds, seeded] = createdIn(() => (typeof cotangents === 'function' ? cotangents(outputs) : cotangents))
  const grads = backward(outputs, leaves, seeds, createGraph, owned).map((g, k) => g ?? zeros(inputs[k].shape, inputs[k].dtype))
  // without a graph, nothing uses the leaves and the cotangents created here any more
  if (!createGraph) for (const tensor of [...leaves, ...seeded]) tensor.dispose()
  return [settle(outputs, owned, createGraph), grads]
}

/**
 * Jacobian-vector product: the outputs of `f` at `inputs` and their directional derivatives along `tangents`.
 *
 * Computed with two reverse passes.
 */
export function jvp(f: (...inputs: Tensor[]) => Outputs, inputs: Tensor[], tangents: Tensor[]): [outputs: Tensor[], tangents: Tensor[]] {
  return tidy(() => {
    const leaves = inputs.map(leaf)
    const outputs = withGrad(true, () => list(f(...leaves)))
    const dummies = outputs.map((y) => leaf(zeros(y.shape, y.dtype)))
    const grads = backward(outputs, leaves, dummies, true)
    const used = grads.map((g, k) => (g ? k : -1)).filter((k) => k >= 0)
    const result = backward(
      used.map((k) => grads[k]!),
      dummies,
      used.map((k) => tangents[k]),
    )
    return [outputs.map((y) => y.detach()), result.map((t, k) => t ?? zeros(outputs[k].shape, outputs[k].dtype))]
  })
}

/** The value of the scalar function `f` at `inputs` and its gradients. */
export function valueAndGrad(f: (...inputs: Tensor[]) => Tensor, inputs: Tensor[], createGraph = false): [value: Tensor, grads: Tensor[]] {
  const seed = ([value]: Tensor[]): Tensor[] => {
    if (value.size !== 1) throw new Error(`Gradients need a scalar function, got shape [${value.shape}]`)
    return [ones(value.shape, value.dtype)]
  }
  const [[value], grads] = vjp(f, inputs, seed, createGraph)
  return [value, grads]
}

/** Gradients of the scalar function `f` at `inputs`. */
export const grad = (f: (...inputs: Tensor[]) => Tensor, inputs: Tensor[], createGraph = false): Tensor[] =>
  valueAndGrad(f, inputs, createGraph)[1]

/**
 * The outputs of `f` at `inputs` without the graph of the operations of `f`: the vjp evaluates `f` again and
 * differentiates that run, so that its graph is alive only during the vjp.
 *
 * For a long chain of operations, split into checkpoints, this trades a second evaluation for the memory of all
 * but one of the graphs. `f` may depend on tensors that require gradients only through `inputs`, its outputs
 * share a dtype, and the result cannot be differentiated twice.
 */
export function checkpoint(f: (...inputs: Tensor[]) => Tensor[], inputs: Tensor[]): Tensor[] {
  const [outputs, owned] = createdIn(() => noGrad(() => f(...inputs)))
  if (!inputs.some((x) => x.requiresGrad)) return outputs
  // one tensor holds all outputs, as a node of the graph has a single output
  const shapes = outputs.map((y) => y.shape)
  const starts = shapes.map((_, k) => shapes.slice(0, k).reduce((sum, shape) => sum + sizeOf(shape), 0))
  const unpack = (packed: Tensor): Tensor[] => shapes.map((shape, k) => reshape(narrow(packed, 0, starts[k], sizeOf(shape)), shape))
  const packed = cat(outputs.map((y) => reshape(y, [-1])))
  for (const tensor of owned) tensor.dispose()
  return unpack(record(packed, inputs, (g) => vjp(f, inputs, unpack(g))[1], inputs))
}
