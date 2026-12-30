"""Fit a sum of Gaussian functions to the measured k-space data on the Wasm CPU. This may take a minute."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from reconstruction import ReconstructionParams, setting, solve

if TYPE_CHECKING:
    from mr2.data import IData, KData

name = "Gaussian splat"


@dataclass(frozen=True)
class Params(ReconstructionParams):
    device: str = setting("cpu", labels={"cpu": "CPU (Wasm)"})
    gaussians: int = setting(512, minimum=1)
    iterations: int = setting(75, minimum=1)
    learning_rate: float = setting(0.03, minimum=1e-8)


def run(kdata: "KData", params: Params) -> "IData":
    from mr2.algorithms.reconstruction import GaussianSplatReconstruction

    recon = GaussianSplatReconstruction(
        kdata,
        csm=None,
        n_gaussians=params.gaussians,
        max_iterations=params.iterations,
        learning_rate=params.learning_rate,
    )
    return solve(recon, kdata, params)
