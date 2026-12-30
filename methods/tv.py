"""Reduce noise while preserving edges using in-plane total variation."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from reconstruction import ReconstructionParams, setting, solve

if TYPE_CHECKING:
    from mr2.data import IData, KData

name = "Total variation"


@dataclass(frozen=True)
class Params(ReconstructionParams):
    iterations: int = setting(10, minimum=1, description="Maximum PDHG steps.")
    initialization: int = setting(5, minimum=0, title="Initial CG steps")
    regularization: float = setting(0.01, minimum=0, title="Regularization (λ)")


def run(kdata: "KData", params: Params) -> "IData":
    from mr2.algorithms.reconstruction import TotalVariationRegularizedReconstruction

    recon = TotalVariationRegularizedReconstruction(
        kdata,
        csm=None,
        max_iterations=params.iterations,
        initialization_iterations=params.initialization,
        regularization_dim=(-2, -1),
        regularization_weight=params.regularization,
    )
    return solve(recon, kdata, params)
