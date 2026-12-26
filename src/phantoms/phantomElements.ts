/** Parameters of an ellipse. Centre and radii are relative to the field of view, which spans [-0.5, 0.5). */
export interface EllipseParameters {
  /** Center of the ellipse in x direction. */
  centerX: number
  /** Center of the ellipse in y direction. */
  centerY: number
  /** Radius (half axis) in x direction. */
  radiusX: number
  /** Radius (half axis) in y direction. */
  radiusY: number
  /** Intensity of the ellipse, which is added to that of overlapping ellipses. */
  intensity: number
}
