/** 1D, 2D and 3D density compensation with the Voronoi method, computed on the host. */
import Delaunator from 'delaunator'

import { sizeOf, tensor } from '../../tensor/index.ts'
import type { Tensor } from '../../tensor/index.ts'

/** Density compensation of the samples `values` of a 1D trajectory: the length of the Voronoi cell of each sample. */
function cells1d(values: ArrayLike<number>): Float32Array {
  const order = Uint32Array.from({ length: values.length }, (_, i) => i).sort((a, b) => values[a] - values[b])
  const unique: number[] = []
  const counts: number[] = []
  const inverse = new Uint32Array(values.length)
  for (const i of order) {
    if (!unique.length || values[i] !== unique.at(-1)) {
      unique.push(values[i])
      counts.push(0)
    }
    inverse[i] = unique.length - 1
    counts[inverse[i]]++
  }
  // central differences; the outer samples get twice the distance to their only neighbour
  const last = unique.length - 1
  const lengths = unique.map((_, i) => (unique[Math.min(i + 1, last)] - unique[Math.max(i - 1, 0)]) / (i === 0 || i === last ? 1 : 2))
  if (last === 0) lengths[0] = 1
  // repeated points share their cell
  return Float32Array.from(inverse, (u) => lengths[u] / counts[u])
}

/** Sites `(count, 3)` sorted into the cells of a uniform grid that has about one cell per site. */
class SiteGrid {
  /** Coordinates (x, y, z) of the sites. */
  readonly points: Float64Array
  /** Number of grid cells along each direction. */
  readonly perDim: number
  /** Edge length of a grid cell. */
  readonly cellSize: number
  /** Smallest coordinate of the sites along each direction. */
  private readonly low: number[]
  /** Start of the sites of each grid cell in `order`, with the number of sites as last entry. */
  private readonly start: Int32Array
  /** Indices of the sites, sorted by grid cell. */
  private readonly order: Int32Array
  /** Flat index of the grid cell of each site. */
  private readonly cellOf: Int32Array

  /** Sort the sites into the grid. */
  constructor(points: Float64Array) {
    const count = points.length / 3
    const along = (k: number): Float64Array => points.filter((_, i) => i % 3 === k)
    this.points = points
    this.perDim = Math.max(1, Math.ceil(Math.cbrt(count)))
    this.low = [0, 1, 2].map((k) => along(k).reduce((a, b) => Math.min(a, b)))
    const extent = Math.max(...this.low.map((low, k) => along(k).reduce((a, b) => Math.max(a, b)) - low))
    this.cellSize = extent / this.perDim || 1
    this.cellOf = Int32Array.from({ length: count }, (_, i) => this.low.reduce((cell, _, k) => cell * this.perDim + this.cell(points[i * 3 + k], k), 0))
    this.start = new Int32Array(this.perDim ** 3 + 1)
    for (const cell of this.cellOf) this.start[cell + 1]++
    for (let cell = 0; cell < this.start.length - 1; cell++) this.start[cell + 1] += this.start[cell]
    const next = this.start.slice(0, -1)
    this.order = new Int32Array(count)
    this.cellOf.forEach((cell, i) => (this.order[next[cell]++] = i))
  }

  /** Index along direction `k` of the grid cell that contains the coordinate `x`. */
  private cell(x: number, k: number): number {
    return Math.min(this.perDim - 1, Math.max(0, Math.floor((x - this.low[k]) / this.cellSize)))
  }

  /** Estimate of the distance between sites around site `i`, from the number of sites in its grid cell. */
  spacing(i: number): number {
    const cell = this.cellOf[i]
    return this.cellSize / Math.cbrt(this.start[cell + 1] - this.start[cell])
  }

  /**
   * The other sites within `radius` of site `i` along each direction that are not within `searched` along all
   * directions, and whether all grid cells were searched.
   */
  near(i: number, radius: number, searched = -1): [sites: number[], complete: boolean] {
    const { points } = this
    const range = [0, 1, 2].map((k) => [this.cell(points[i * 3 + k] - radius, k), this.cell(points[i * 3 + k] + radius, k)])
    const sites: number[] = []
    for (let a = range[0][0]; a <= range[0][1]; a++) {
      for (let b = range[1][0]; b <= range[1][1]; b++) {
        const row = (a * this.perDim + b) * this.perDim
        for (let q = this.start[row + range[2][0]]; q < this.start[row + range[2][1] + 1]; q++) {
          const j = this.order[q]
          let distance = 0
          for (let k = 0; k < 3; k++) distance = Math.max(distance, Math.abs(points[j * 3 + k] - points[i * 3 + k]))
          if (j !== i && distance <= radius && distance > searched) sites.push(j)
        }
      }
    }
    return [sites, range.every(([first, last]) => first === 0 && last === this.perDim - 1)]
  }
}

/** Corners (u, v) of the square with half side one, in the order of a polygon. */
const SQUARE = [-1, -1, 1, -1, 1, 1, -1, 1]
/** Outward normals of the faces of a cube. */
const NORMALS = [0, 1, 2, 3, 4, 5].map((f) => [0, 1, 2].map((k) => (k === f >> 1 ? 2 * (f % 2) - 1 : 0)))

/**
 * Convex polyhedron around a site that is cut by half-spaces, given by its faces. Coordinates are relative to the
 * site. The buffers are reused for all cells.
 */
class Cell {
  /** Largest squared distance of a vertex from the site. */
  reach = 0
  /** Vertices (x, y, z) of the faces one after the other, and buffers for the faces after a cut and for the new face. */
  private vertices = new Float64Array(768)
  private next = new Float64Array(768)
  private cap = new Float64Array(768)
  private nextCap = new Float64Array(768)
  /** End of each face in `vertices`, and normal and offset of its plane. */
  private ends: number[] = []
  private planes: number[] = []
  /** Bounding box of the vertices. */
  private box = new Float64Array(6)
  /** Whether the last cut removed a part of the cell. */
  private changed = false
  /** Relative positions of the sites that cut the cell and their squared distances. */
  private relative = new Float64Array(3)
  private distances = new Float64Array(1)
  private nearestFirst = new Uint32Array(1)

  /** Start with the cube with half side `halfSide`. */
  reset(halfSide: number): this {
    this.ends.length = 0
    for (let f = 0; f < 6; f++) {
      const [x, y, z] = NORMALS[f]
      this.ends.push(this.square(x, y, z, halfSide, halfSide, this.vertices, 12 * f))
      this.planes.splice(4 * f, 4, x, y, z, halfSide)
    }
    this.bound()
    return this
  }

  /** Write the corners of the square with half side `halfSide` in the plane `x · normal = offset` to `target` at `to` and return its end. */
  private square(x: number, y: number, z: number, offset: number, halfSide: number, target: Float64Array, to: number): number {
    // two directions in the plane: the normal crossed with the axis of its smallest component, and the normal crossed with that
    let [ux, uy, uz] = [0, z, -y]
    if (Math.abs(y) < Math.abs(x) && Math.abs(y) <= Math.abs(z)) [ux, uy, uz] = [-z, 0, x]
    else if (Math.abs(z) < Math.abs(x) && Math.abs(z) < Math.abs(y)) [ux, uy, uz] = [y, -x, 0]
    const [vx, vy, vz] = [y * uz - z * uy, z * ux - x * uz, x * uy - y * ux]
    const centre = offset / (x * x + y * y + z * z)
    const [lengthU, lengthV] = [halfSide / Math.hypot(ux, uy, uz), halfSide / Math.hypot(vx, vy, vz)]
    for (let c = 0; c < 8; c += 2) {
      const [u, v] = [SQUARE[c] * lengthU, SQUARE[c + 1] * lengthV]
      target[to++] = x * centre + u * ux + v * vx
      target[to++] = y * centre + u * uy + v * vy
      target[to++] = z * centre + u * uz + v * vz
    }
    return to
  }

  /**
   * Write the part `x · normal <= offset` of the polygon `source[start:end]` to `target` at `to` and return its
   * end. Sets `changed` if a part is cut off.
   */
  private clip(source: Float64Array, start: number, end: number, target: Float64Array, to: number, x: number, y: number, z: number, offset: number): number {
    let b = source[end - 3] * x + source[end - 2] * y + source[end - 1] * z - offset
    let changed = false
    for (let i = end - 3, j = start; j < end; i = j, j += 3) {
      const a = b
      b = source[j] * x + source[j + 1] * y + source[j + 2] * z - offset
      if (a <= 0 !== b <= 0) {
        const t = a / (a - b)
        target[to++] = source[i] + t * (source[j] - source[i])
        target[to++] = source[i + 1] + t * (source[j + 1] - source[i + 1])
        target[to++] = source[i + 2] + t * (source[j + 2] - source[i + 2])
      }
      if (b <= 0) {
        target[to++] = source[j]
        target[to++] = source[j + 1]
        target[to++] = source[j + 2]
      } else changed = true
    }
    this.changed = changed
    return to
  }

  /** Keep the part `x · normal <= offset`. */
  cut(x: number, y: number, z: number, offset: number): void {
    const { box, ends, planes } = this
    // a half-space that contains the bounding box cuts nothing
    if (Math.max(x * box[0], x * box[3]) + Math.max(y * box[1], y * box[4]) + Math.max(z * box[2], z * box[5]) <= offset) return
    // a cut adds at most one vertex to each face
    if (this.next.length < ends.at(-1)! + 3 * (2 * ends.length + 8)) {
      const [vertices, next, cap, nextCap] = [0, 1, 2, 3].map(() => new Float64Array(2 * this.next.length))
      vertices.set(this.vertices)
      Object.assign(this, { vertices, next, cap, nextCap })
    }
    // the new face is a square in the cutting plane, cut by the planes of the faces that are cut
    let [nFaces, start, to, capEnd, cutOff] = [0, 0, 0, 0, false]
    for (let f = 0; f < ends.length; f++) {
      const end = this.clip(this.vertices, start, ends[f], this.next, to, x, y, z, offset)
      start = ends[f]
      if (this.changed) {
        cutOff = true
        capEnd ||= this.square(x, y, z, offset, 2 * Math.sqrt(this.reach), this.cap, 0)
        capEnd = this.clip(this.cap, 0, capEnd, this.nextCap, 0, planes[4 * f], planes[4 * f + 1], planes[4 * f + 2], planes[4 * f + 3])
        ;[this.cap, this.nextCap] = [this.nextCap, this.cap]
      }
      if (end - to < 9) continue
      for (let k = 0; k < 4; k++) planes[4 * nFaces + k] = planes[4 * f + k]
      ends[nFaces++] = to = end
    }
    if (!cutOff) return
    if (capEnd >= 9) {
      this.next.set(this.cap.subarray(0, capEnd), to)
      planes.splice(4 * nFaces, 4, x, y, z, offset)
      ends[nFaces++] = to + capEnd
    }
    ends.length = nFaces
    ;[this.vertices, this.next] = [this.next, this.vertices]
    this.bound()
  }

  /** Update the reach and the bounding box. */
  private bound(): void {
    const { box, vertices } = this
    const end = this.ends.at(-1)!
    let reach = 0
    box.fill(0)
    for (let v = 0; v < end; v += 3) {
      const [x, y, z] = [vertices[v], vertices[v + 1], vertices[v + 2]]
      reach = Math.max(reach, x * x + y * y + z * z)
      box[0] = Math.min(box[0], x)
      box[1] = Math.min(box[1], y)
      box[2] = Math.min(box[2], z)
      box[3] = Math.max(box[3], x)
      box[4] = Math.max(box[4], y)
      box[5] = Math.max(box[5], z)
    }
    this.reach = reach
  }

  /** Cut by the bisectors between site `i` of `points` `(count, 3)` and the sites `others`, in the order of their distance. */
  cutByBisectors(points: Float64Array, i: number, others: number[]): void {
    if (this.distances.length < others.length) {
      this.distances = new Float64Array(2 * others.length)
      this.relative = new Float64Array(6 * others.length)
      this.nearestFirst = new Uint32Array(2 * others.length)
    }
    const { relative, distances, nearestFirst } = this
    others.forEach((j, n) => {
      distances[n] = 0
      for (let k = 0; k < 3; k++) {
        relative[n * 3 + k] = points[j * 3 + k] - points[i * 3 + k]
        distances[n] += relative[n * 3 + k] ** 2
      }
      // insertion sort: the few neighbours come in no particular order
      let rank = n
      for (; rank > 0 && distances[nearestFirst[rank - 1]] > distances[n]; rank--) nearestFirst[rank] = nearestFirst[rank - 1]
      nearestFirst[rank] = n
    })
    for (const n of nearestFirst.subarray(0, others.length)) {
      // a site further away than twice the most distant vertex cannot cut the cell
      if (distances[n] > 4 * this.reach) break
      const [x, y, z] = [relative[3 * n], relative[3 * n + 1], relative[3 * n + 2]]
      this.cut(x, y, z, (x * x + y * y + z * z) / 2)
    }
  }

  /** Keep the part within the cube with half side `halfSide`. */
  cutToCube(halfSide: number): void {
    for (const [x, y, z] of NORMALS) this.cut(x, y, z, halfSide)
  }

  /** Volume of the polyhedron. */
  measure(): number {
    const v = this.vertices
    let [total, start] = [0, 0]
    for (const end of this.ends) {
      for (let i = start + 3; i < end - 3; i += 3) {
        const det =
          v[start] * (v[i + 1] * v[i + 5] - v[i + 2] * v[i + 4]) -
          v[start + 1] * (v[i] * v[i + 5] - v[i + 2] * v[i + 3]) +
          v[start + 2] * (v[i] * v[i + 4] - v[i + 1] * v[i + 3])
        total += Math.abs(det) / 6
      }
      start = end
    }
    return total
  }
}

/** Value at the fraction `q` of the sorted values, linearly interpolated. */
const quantile = (sorted: ArrayLike<number>, q: number): number => {
  const position = q * (sorted.length - 1)
  const below = Math.floor(position)
  return sorted[below] + (position - below) * (sorted[Math.min(below + 1, sorted.length - 1)] - sorted[below])
}

/** The sites `points` of shape `(count, dim)`, followed by the `2^dim` corners of a large box around them. */
function withCorners(points: Float64Array, dim: number): Float64Array {
  const side = 10 * points.reduce((a, b) => Math.max(a, Math.abs(b)), 0)
  const all = new Float64Array(points.length + 2 ** dim * dim)
  all.set(points)
  for (let p = points.length; p < all.length; p++) all[p] = ((p / dim) >> (p % dim)) & 1 ? side : -side
  return all
}

/**
 * Areas of the Voronoi cells of the distinct sites `points` of shape `(count, 2)`, with corner points of a large
 * bounding box as additional sites.
 *
 * The perpendicular bisectors split each triangle of the Delaunay triangulation into the parts nearest to its
 * corners. A side contributes an eighth of its squared length times the cotangent of the opposite angle to the
 * cells of both of its ends. The contributions are negative for obtuse angles and sum up to the area.
 */
function cellAreas(points: Float64Array): Float64Array {
  const sites = withCorners(points, 2)
  const { triangles } = new Delaunator(sites)
  const areas = new Float64Array(sites.length / 2)
  for (let t = 0; t < triangles.length; t++) {
    const first = t - (t % 3)
    const [a, b, c] = [triangles[t], triangles[first + ((t + 1) % 3)], triangles[first + ((t + 2) % 3)]]
    const [ux, uy] = [sites[2 * a] - sites[2 * c], sites[2 * a + 1] - sites[2 * c + 1]]
    const [vx, vy] = [sites[2 * b] - sites[2 * c], sites[2 * b + 1] - sites[2 * c + 1]]
    const part = (((ux - vx) ** 2 + (uy - vy) ** 2) * (ux * vx + uy * vy)) / Math.abs(ux * vy - uy * vx) / 8
    areas[a] += part
    areas[b] += part
  }
  return areas.subarray(0, points.length / 2)
}

/**
 * Volumes of the Voronoi cells of the distinct sites `points` of shape `(count, 3)`, with corner points of a large
 * bounding box as additional sites.
 *
 * The neighbours of a site are searched in a growing surrounding, up to a limit. A cell is final once no site
 * outside of the surrounding can cut it; otherwise its part in a smaller cube is a lower bound of its size. If
 * this bound makes it an outlier for certain it is not refined, as outliers are replaced anyway. The other cells
 * are computed again with a larger limit.
 */
function cellVolumes(points: Float64Array): Float64Array {
  const count = points.length / 3
  const grid = new SiteGrid(points)
  const sites = withCorners(points, 3)
  const corners = [0, 1, 2, 3, 4, 5, 6, 7].map((c) => count + c)
  const volumes = new Float64Array(count)
  const cell = new Cell()
  let pending = Array.from(volumes.keys())
  for (let limit = 4; pending.length; limit *= 2) {
    pending = pending.filter((i) => {
      cell.reset(4 * Math.abs(sites.at(-1)!)).cutByBisectors(sites, i, corners)
      let [radius, searched, closed] = [2 * grid.spacing(i), -1, false]
      for (;;) {
        const [neighbours, complete] = grid.near(i, radius, searched)
        cell.cutByBisectors(points, i, neighbours)
        // sites outside of twice the reach cannot cut the cell
        closed = complete || 4 * cell.reach <= radius ** 2
        const next = Math.min(2 * Math.sqrt(cell.reach) * (1 + 1e-9), 1.5 * radius)
        if (closed || next > limit * grid.spacing(i)) break
        ;[radius, searched] = [next, radius]
      }
      // sites outside of the searched surrounding cannot cut a cube of this size
      if (!closed) cell.cutToCube(radius / (1 + Math.sqrt(3)))
      volumes[i] = cell.measure()
      return !closed
    })
    const open = new Set(pending)
    const closed = volumes.filter((_, i) => !open.has(i)).sort()
    if (Math.ceil(0.75 * (count - 1)) >= closed.length) continue
    // the bound is largest with the upper quartile of infinite open cells and the lower quartile of their lower bounds
    const upper = quantile(Float64Array.from({ length: count }, (_, i) => closed[Math.min(i, closed.length - 1)]), 0.75)
    const bound = 2.5 * upper - 1.5 * quantile(volumes.slice().sort(), 0.25)
    pending = pending.filter((i) => volumes[i] <= bound)
  }
  return volumes
}

/**
 * For each site of `points` `(count, 3)` the site that represents it: sites within `tolerance` of a site are
 * merged with it, in the order of the sites.
 */
function mergeClose(points: Float64Array, tolerance: number): Int32Array {
  const count = points.length / 3
  const grid = new SiteGrid(points)
  const owner = Int32Array.from({ length: count }, (_, i) => i)
  const assigned = new Uint8Array(count)
  const close = (i: number, j: number): boolean => Math.hypot(points[3 * i] - points[3 * j], points[3 * i + 1] - points[3 * j + 1], points[3 * i + 2] - points[3 * j + 2]) <= tolerance
  for (let i = 0; i < count; i++) {
    if (assigned[i]) continue
    const neighbours = grid.near(i, tolerance)[0].filter((j) => close(i, j))
    if (!neighbours.length) continue
    for (const j of [i, ...neighbours]) {
      if (assigned[j]) continue
      owner[j] = i
      assigned[j] = 1
    }
  }
  return owner
}

/**
 * Density compensation of the samples of a 2D or 3D trajectory: the area or volume of the Voronoi cell of each
 * sample. `coordinates` holds the positions of all samples along each direction.
 */
function cells2d3d(coordinates: readonly ArrayLike<number>[]): Float32Array {
  const dim = coordinates.length
  const nSamples = coordinates[0].length
  const compare = (a: number, b: number): number => {
    for (const c of coordinates) if (c[a] !== c[b]) return c[a] - c[b]
    return 0
  }
  // distinct positions in lexicographic order
  const order = Uint32Array.from({ length: nSamples }, (_, i) => i).sort(compare)
  let inverse = new Int32Array(nSamples)
  let sites: number[] = []
  order.forEach((i, n) => {
    if (n === 0 || compare(order[n - 1], i) !== 0) sites.push(i)
    inverse[i] = sites.length - 1
  })
  let points = Float64Array.from({ length: sites.length * dim }, (_, p) => coordinates[p % dim][sites[Math.floor(p / dim)]])
  if (dim === 3) {
    // nearly coincident points are treated as repeated samples
    const furthest = points.reduce((a, b) => Math.max(a, Math.abs(b)), 0)
    const owner = mergeClose(points, Math.sqrt(Number.EPSILON) * furthest * 10)
    const cluster = new Int32Array(owner.length)
    sites = []
    owner.forEach((o, i) => {
      if (o === i) cluster[i] = sites.push(i) - 1
    })
    inverse = inverse.map((u) => cluster[owner[u]])
    points = Float64Array.from({ length: sites.length * 3 }, (_, p) => points[sites[Math.floor(p / 3)] * 3 + (p % 3)])
  }
  const counts = new Int32Array(sites.length)
  for (const u of inverse) counts[u]++

  // cells that are unbounded without the corner points are outliers and get the mean of the largest 1% of the others
  const dcf = dim === 2 ? cellAreas(points) : cellVolumes(points)
  const sorted = dcf.slice().sort()
  // values above the upper quartile plus 1.5 times the interquartile range are outliers
  const bound = 2.5 * quantile(sorted, 0.75) - 1.5 * quantile(sorted, 0.25)
  const nRegular = sorted.length - sorted.filter((value) => value > bound).length
  const largest = sorted.subarray(Math.floor(0.99 * nRegular), nRegular)
  const fill = largest.reduce((a, b) => a + b, 0) / largest.length
  return Float32Array.from(inverse, (u) => (dcf[u] > bound ? fill : dcf[u]) / counts[u])
}

/**
 * Calculate the sample density compensation function of a 1D trajectory.
 *
 * The weight of a sample is the length of its Voronoi cell: half the distance between its two neighbours, and at
 * both ends the distance to the only neighbour. Repeated positions share their weight, and a single position has a
 * weight of one. The computation runs on the host, after reading the trajectory back.
 *
 * All values of `traj` are one trajectory; there are no batch dimensions. See `DcfData.fromTrajVoronoi` for whole
 * trajectories.
 *
 * @param traj - K-space positions of the samples, in any shape.
 * @returns Density compensation values with the shape of `traj`.
 */
export async function dcf1d(traj: Tensor): Promise<Tensor> {
  return tensor(cells1d(await traj.cast('float32').data()), { shape: traj.shape })
}

/**
 * Calculate the sample density compensation function using the Voronoi method.
 *
 * The Voronoi tessellation assigns each point in k-space the region that is closer to it than to any other point.
 * The weight of a sample is the area of its region in 2D or its volume in 3D. Points at the edge of k-space have
 * large or unbounded regions; they are detected as outliers and get the mean of the largest 1% of the other
 * weights. Repeated positions, and nearly coincident positions in 3D, share their weight. The computation runs on
 * the host, after reading the trajectory back.
 *
 * Unlike in the Python package, leading dimensions are accepted and are independent trajectories. See also
 * `DcfData.fromTrajVoronoi`.
 *
 * @param traj - K-space positions, shape `(*batch, 2 or 3, k2, k1, k0)`.
 * @returns Density compensation values, shape `(*batch, k2, k1, k0)`.
 * @throws If the trajectory has neither 2 nor 3 directions.
 */
export async function dcf2d3dVoronoi(traj: Tensor): Promise<Tensor> {
  const dim = traj.shape.at(-4)
  if (dim !== 2 && dim !== 3) throw new Error(`Only 2D or 3D trajectories supported, not ${dim}D.`)
  const values = await traj.cast('float32').data()
  const nSamples = sizeOf(traj.shape.slice(-3))
  const dcf = new Float32Array(values.length / dim)
  for (let start = 0; start < dcf.length; start += nSamples) {
    const coordinates = Array.from({ length: dim }, (_, k) => values.subarray(start * dim + k * nSamples, start * dim + (k + 1) * nSamples))
    dcf.set(cells2d3d(coordinates), start)
  }
  return tensor(dcf, { shape: traj.shape.toSpliced(-4, 1) })
}
