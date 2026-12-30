"""Apply the adjoint Fourier operator and combine the receiver coils."""

from typing import TYPE_CHECKING

from reconstruction import ReconstructionParams as Params
from reconstruction import solve

if TYPE_CHECKING:
    from mr2.data import IData, KData

name = "Direct"


def run(kdata: "KData", params: Params) -> "IData":
    from mr2.algorithms.reconstruction import DirectReconstruction

    return solve(DirectReconstruction(kdata, csm=None), kdata, params)
