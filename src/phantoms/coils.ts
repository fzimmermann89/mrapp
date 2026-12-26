/** Numerical coil simulations. */
import type { SpatialDimension } from '../data/SpatialDimension.ts'
import type { Tensor } from '../tensor/index.ts'
import { arange, atan2, polar, tidy } from '../tensor/index.ts'

/** Options of `birdcage2d`. */
export interface Birdcage2dOptions {
  /** Radius of the birdcage relative to the image size. Default 1.5. */
  relativeRadius?: number
  /** Normalise the sensitivities by their root-sum-of-squares. Default true. */
  normalizeWithRss?: boolean
}

/**
 * Numerical simulation of 2D birdcage coil sensitivities.
 *
 * The coils are placed equidistantly on an ellipse around the image, with half axes of `relativeRadius` times
 * the image size. The magnitude of a sensitivity is the inverse distance to its coil, the phase the angle
 * towards it.
 *
 * @param nCoils - Number of coil elements.
 * @param imageDimensions - Number of voxels in the image. This is a 2D simulation, so the output has
 *   `imageDimensions.x` and `imageDimensions.y` voxels and a singleton z dimension.
 * @param options - See {@link Birdcage2dOptions}.
 * @returns Complex sensitivities of shape `(1, nCoils, 1, imageDimensions.y, imageDimensions.x)`.
 *
 * This function is strongly inspired by the ISMRMRD Python tools (https://github.com/ismrmrd/ismrmrd-python-tools).
 * The associated license information can be found at the end of this file.
 */
export function birdcage2d(nCoils: number, imageDimensions: SpatialDimension<number>, options: Birdcage2dOptions = {}): Tensor {
  const { relativeRadius = 1.5, normalizeWithRss = true } = options
  const [ny, nx] = [imageDimensions.y, imageDimensions.x]
  return tidy(() => {
    const xCo = arange(nx).sub(nx >> 1)
    const yCo = arange(ny).sub(ny >> 1).reshape([ny, 1])
    const c = arange(nCoils).reshape([nCoils, 1, 1])
    const coilCenterX = c.mul((2 * Math.PI) / nCoils).cos().mul(nx * relativeRadius)
    const coilCenterY = c.mul((2 * Math.PI) / nCoils).sin().mul(ny * relativeRadius)
    const coilPhase = c.mul((-2 * Math.PI) / nCoils)

    const [dx, dy] = [xCo.sub(coilCenterX), yCo.sub(coilCenterY)]
    const rr = dx.square().add(dy.square()).sqrt()
    const phi = atan2(dx, dy.neg()).add(coilPhase)
    let sensitivities = polar(rr.reciprocal(), phi)

    if (normalizeWithRss) {
      const rss = sensitivities.abs().square().sum(0, true).sqrt()
      sensitivities = sensitivities.div(rss.add(1e-8))
    }
    return sensitivities.reshape([1, nCoils, 1, ny, nx])
  })
}

// License information from https://github.com/ismrmrd/ismrmrd-python-tools

// ISMRMRD-PYTHON-TOOLS SOFTWARE LICENSE JULY 2016

// PERMISSION IS HEREBY GRANTED, FREE OF CHARGE, TO ANY PERSON OBTAINING
// A COPY OF THIS SOFTWARE AND ASSOCIATED DOCUMENTATION FILES (THE
// "SOFTWARE"), TO DEAL IN THE SOFTWARE WITHOUT RESTRICTION, INCLUDING
// WITHOUT LIMITATION THE RIGHTS TO USE, COPY, MODIFY, MERGE, PUBLISH,
// DISTRIBUTE, SUBLICENSE, AND/OR SELL COPIES OF THE SOFTWARE, AND TO
// PERMIT PERSONS TO WHOM THE SOFTWARE IS FURNISHED TO DO SO, SUBJECT TO
// THE FOLLOWING CONDITIONS:

// THE ABOVE COPYRIGHT NOTICE, THIS PERMISSION NOTICE, AND THE LIMITATION
// OF LIABILITY BELOW SHALL BE INCLUDED IN ALL COPIES OR REDISTRIBUTIONS
// OF SUBSTANTIAL PORTIONS OF THE SOFTWARE.

// SOFTWARE IS BEING DEVELOPED IN PART AT THE NATIONAL HEART, LUNG, AND BLOOD
// INSTITUTE, NATIONAL INSTITUTES OF HEALTH BY AN EMPLOYEE OF THE FEDERAL
// GOVERNMENT IN THE COURSE OF HIS OFFICIAL DUTIES. PURSUANT TO TITLE 17,
// SECTION 105 OF THE UNITED STATES CODE, THIS SOFTWARE IS NOT SUBJECT TO
// COPYRIGHT PROTECTION AND IS IN THE PUBLIC DOMAIN. EXCEPT AS CONTAINED IN
// THIS NOTICE, THE NAME OF THE AUTHORS, THE NATIONAL HEART, LUNG, AND BLOOD
// INSTITUTE (NHLBI), OR THE NATIONAL INSTITUTES OF HEALTH (NIH) MAY NOT
// BE USED TO ENDORSE OR PROMOTE PRODUCTS DERIVED FROM THIS SOFTWARE WITHOUT
// SPECIFIC PRIOR WRITTEN PERMISSION FROM THE NHLBI OR THE NIH.THE SOFTWARE IS
// PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
// FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
// IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
// IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
