/**
 * Group coordinate directions connected through non-singleton sample axes.
 *
 * The coordinates have three trailing sample axes, with constant axes reduced to singletons. Each group holds the
 * indices of directions that have to be processed together. Directions that are constant over all samples are
 * left out. Independent groups can be compensated separately and their weights multiplied.
 *
 * @param coordinates - One entry per direction, e.g. the tensors `kz`, `ky`, `kx` of shape `(*other, k2, k1, k0)`.
 *   Only the shapes are used.
 * @returns The groups, each a sorted list of indices into `coordinates`.
 */
export function trajectoryGroups(coordinates: readonly { shape: readonly number[] }[]): number[][] {
  const varies = (i: number, d: number): boolean => coordinates[i].shape.at(d)! > 1
  let groups: number[][] = []
  coordinates.forEach((_, axis) => {
    if (![-3, -2, -1].some((d) => varies(axis, d))) return
    const connected = (group: number[]): boolean => group.some((i) => [-3, -2, -1].some((d) => varies(i, d) && varies(axis, d)))
    groups = [...groups.filter((group) => !connected(group)), [axis, ...groups.filter(connected).flat()].sort((a, b) => a - b)]
  })
  return groups
}
