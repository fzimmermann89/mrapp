import type { ElementaryFunctionalOptions } from '../Functional.ts'
import { L2NormSquared } from './L2NormSquared.ts'

/** Mean squared error: `L2NormSquared` with `divideByN` on by default. */
export class MSE extends L2NormSquared {
  constructor(options: ElementaryFunctionalOptions = {}) {
    super({ divideByN: true, ...options })
  }
}
