import { step, tidy } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'

/** What an optimizer passes to its callback after each iteration. */
export interface OptimizerStatus {
  /** Current estimate of the solution. */
  solution: Tensor[]
  iterationNumber: number
}

/** Callback of an optimizer. Returning `false` stops the iterations. */
export type OptimizerCallback<S extends OptimizerStatus = OptimizerStatus> = (status: S) => boolean | void

/** Call `callback` with the status that `create` returns and dispose the tensors created for it. Returns false if the callback did. */
export function report<S extends OptimizerStatus>(callback: OptimizerCallback<S>, create: () => S): boolean | void {
  const status = tidy(create)
  try {
    return callback(status)
  } finally {
    step(status, () => undefined)
  }
}
