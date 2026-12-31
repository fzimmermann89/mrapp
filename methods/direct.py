"""Apply the adjoint Fourier operator and combine the receiver coils."""

from mr2.data import IData, KData
from reconstruction import ReconstructionParams as Params, solve

name = "Direct"


def run(kdata: KData, params: Params) -> IData:
    from mr2.algorithms.reconstruction import DirectReconstruction

    return solve(DirectReconstruction(kdata, csm=None), kdata, params)
