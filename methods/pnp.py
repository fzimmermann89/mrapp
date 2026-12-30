"""Alternate CG data consistency with a residual CNN trained on fastMRI brain scans."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from reconstruction import ReconstructionParams, setting, solve

if TYPE_CHECKING:
    from mr2.data import IData, KData

name = "PnP-ADMM"
assets = ("modl-fastmri.f32",)


@dataclass(frozen=True)
class Params(ReconstructionParams):
    iterations: int = setting(3, minimum=1, title="ADMM iterations")
    rho: float = setting(0.4, minimum=1e-9, title="ADMM penalty (ρ)")
    cg_iterations: int = setting(4, minimum=1, title="CG iterations")


def run(kdata: "KData", params: Params) -> "IData":
    from modl import MoDL
    from mr2.algorithms.reconstruction import PlugAndPlayReconstruction

    model = MoDL.from_bytes(Path("modl-fastmri.f32").read_bytes())
    model.to("cuda" if params.device == "gpu" else "cpu")
    recon = PlugAndPlayReconstruction(
        kdata,
        csm=None,
        denoiser=model.denoise,
        tau=1 / params.rho,
        max_iterations=params.iterations,
        cg_max_iterations=params.cg_iterations,
        tolerance=0,
        cg_tolerance=0,
    )
    return solve(recon, kdata, params)
