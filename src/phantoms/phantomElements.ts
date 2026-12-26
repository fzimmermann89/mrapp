/** Parameters of an ellipse. Centre and radii are relative to the field of view, which spans [-0.5, 0.5). */
export interface EllipseParameters {
  centerX: number
  centerY: number
  radiusX: number
  radiusY: number
  intensity: number
}
