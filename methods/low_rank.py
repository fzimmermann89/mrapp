"""Penalize the nuclear norm across a series of images. Requires a non-singleton batch axis."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from reconstruction import ReconstructionParams, setting, solve

if TYPE_CHECKING:
    from mr2.data import IData, KData

name = "Low rank"


@dataclass(frozen=True)
class Params(ReconstructionParams):
    series_dim: int = setting(0, minimum=0, title="Series dimension")
    iterations: int = setting(10, minimum=1)
    regularization: float = setting(0.1, minimum=0)


def run(kdata: "KData", params: Params) -> "IData":
    from mr2.algorithms.reconstruction import LowRankReconstruction

    if (
        params.series_dim >= kdata.data.ndim - 4
        or kdata.data.shape[params.series_dim] < 2
    ):
        raise ValueError("Select a series dimension with at least two images.")
    recon = LowRankReconstruction(
        kdata,
        csm=None,
        series_dim=params.series_dim,
        regularization_weight=params.regularization,
        max_iterations=params.iterations,
    )
    return solve(recon, kdata, params)
