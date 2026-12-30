"""Iterative SENSE with Tikhonov regularization to control noise amplification."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from reconstruction import ReconstructionParams, setting, solve

if TYPE_CHECKING:
    from mr2.data import IData, KData

name = "Iterative SENSE"


@dataclass(frozen=True)
class Params(ReconstructionParams):
    iterations: int = setting(
        10, minimum=1, description="Maximum conjugate gradient steps."
    )
    regularization: float = setting(0.01, minimum=0, title="Regularization (λ)")


def run(kdata: "KData", params: Params) -> "IData":
    from mr2.algorithms.reconstruction import RegularizedIterativeSENSEReconstruction

    recon = RegularizedIterativeSENSEReconstruction(
        kdata,
        csm=None,
        n_iterations=params.iterations,
        regularization_weight=params.regularization,
    )
    return solve(recon, kdata, params)
