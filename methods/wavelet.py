"""Promotes sparse wavelet coefficients in each slice or 3D volume."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from reconstruction import ReconstructionParams, initial_image, setting

if TYPE_CHECKING:
    from mr2.data import IData, KData

name = "Wavelet"


@dataclass(frozen=True)
class Params(ReconstructionParams):
    iterations: int = setting(10, minimum=1)
    regularization: float = setting(0.01, minimum=0)


def run(kdata: "KData", params: Params) -> "IData":
    from mr2.algorithms.optimizers import pdhg
    from mr2.data import IData
    from mr2.operators import (
        ProximableFunctionalSeparableSum,
        WaveletOp,
        ZeroPadOp,
    )
    from mr2.operators.functionals import L1Norm, L2NormSquared

    op, image, dims = initial_image(kdata, params)
    weight = image.real.new_tensor(params.regularization)
    shape = image.shape[-len(dims) :]
    padded = tuple(n + n % 2 for n in shape)
    wavelet = WaveletOp(padded, dims, wavelet_name="db2") @ ZeroPadOp(
        dims, shape, padded
    )
    (result,) = pdhg(
        f=ProximableFunctionalSeparableSum(
            L2NormSquared(target=kdata.data), L1Norm(weight=weight)
        ),
        g=None,
        operator=op % wavelet.to(image.device),
        initial_values=(image,),
        max_iterations=params.iterations,
    )
    return IData.from_tensor_and_kheader(result, kdata.header)
