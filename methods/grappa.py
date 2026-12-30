"""Interpolate missing Cartesian samples from the central calibration region."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from reconstruction import ReconstructionParams, setting, solve

if TYPE_CHECKING:
    from mr2.data import IData, KData

name = "GRAPPA"


@dataclass(frozen=True)
class Params(ReconstructionParams):
    kernel_radius: int = setting(2, minimum=1, maximum=4)
    regularization: float = setting(0.01, minimum=0)


def run(kdata: "KData", params: Params) -> "IData":
    from mr2.algorithms.reconstruction import GrappaReconstruction

    width = 2 * params.kernel_radius + 1
    kernel = (1 if kdata.header.encoding_matrix.z == 1 else width, width, width)
    recon = GrappaReconstruction(
        kdata, kdata.acs(), kernel, regularization=params.regularization, csm=None
    )
    return solve(recon, kdata, params)
