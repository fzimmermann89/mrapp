import type { ElementaryFunctionalOptions } from '../Functional.ts'
import { L2NormSquared } from './L2NormSquared.ts'

/**
 * Functional for the mean squared error `f(x) = 1/N || W (x - b) ||_2^2`.
 *
 * `W` is the `weight`, a scalar or a tensor that corresponds to a (block-) diagonal operator applied to the input, `b`
 * the `target` and `N` the number of elements along `dims`. This is `L2NormSquared` with `divideByN` on by default; see
 * there for details.
 */
export class MSE extends L2NormSquared {
  /**
   * @param options - Target, weight and reduction. `divideByN` defaults to `true`; set it to `false` to disable the
   *   division by `N`.
   */
  constructor(options: ElementaryFunctionalOptions = {}) {
    super({ divideByN: true, ...options })
  }
}
