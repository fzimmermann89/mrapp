import { step, tidy } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'

/**
 * What an optimizer passes to its callback after each iteration.
 *
 * The optimizers extend it with the quantities that are specific to them. The tensors belong to the optimizer and
 * are disposed when it continues: a callback that keeps one has to copy it.
 */
export interface OptimizerStatus {
  /** Current estimate of the solution, one tensor per variable. */
  solution: Tensor[]
  /** Index of the iteration that just finished. */
  iterationNumber: number
}

/**
 * Callback of an optimizer, called after each iteration with its status.
 *
 * It can be used to monitor the progress. Returning `false` stops the iterations; the optimizer then returns the
 * current solution.
 */
export type OptimizerCallback<S extends OptimizerStatus = OptimizerStatus> = (status: S) => boolean | void

/**
 * Call a callback with a status that is created for this call only.
 *
 * @param callback - Callback of the optimizer.
 * @param create - Creates the status. The tensors it creates are disposed after the callback returned.
 * @returns What the callback returned; `false` asks the optimizer to stop.
 */
export function report<S extends OptimizerStatus>(callback: OptimizerCallback<S>, create: () => S): boolean | void {
  const status = tidy(create)
  try {
    return callback(status)
  } finally {
    step(status, () => undefined)
  }
}
