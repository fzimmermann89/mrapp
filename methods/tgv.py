"""Second-order total generalized variation preserves edges and smooth intensity changes."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from reconstruction import ReconstructionParams, initial_image, setting

if TYPE_CHECKING:
    from mr2.data import IData, KData

name = "TGV"


@dataclass(frozen=True)
class Params(ReconstructionParams):
    iterations: int = setting(10, minimum=1)
    regularization: float = setting(0.01, minimum=0)
    second_order_ratio: float = setting(2.0, minimum=0)


def run(kdata: "KData", params: Params) -> "IData":
    import torch
    from mr2.algorithms.optimizers import pdhg
    from mr2.data import IData
    from mr2.operators import (
        FiniteDifferenceOp,
        IdentityOp,
        LinearOperatorMatrix,
        SymmetrizedGradientOp,
        ZeroOp,
    )
    from mr2.operators.functionals import L2NormSquared, L21Norm

    op, image, dims = initial_image(kdata, params)
    weight = image.real.new_tensor(params.regularization)
    # MRtwo's tgv_reconstruction example, with the scan's encoding in place of the 2D FFT.
    gradient = FiniteDifferenceOp(dims, mode="forward")
    symmetric = SymmetrizedGradientOp(dims, mode="backward")
    zero = ZeroOp()
    operator = LinearOperatorMatrix(
        (
            (op, zero),
            (gradient, -IdentityOp()),
            (zero, symmetric),
        )
    )
    fidelity = L2NormSquared(target=kdata.data)
    first_order = L21Norm(group_dim=0, weight=weight)
    second_order = L21Norm(group_dim=(0, 1), weight=weight * params.second_order_ratio)

    # Account for non-unitary encoding and 3D gradients when choosing PDHG steps.
    norm = op.operator_norm(torch.randn_like(image), dim=None).amax()
    step = 0.95 / (norm.square() + 8 * len(dims) + 2).sqrt()
    result, _ = pdhg(
        primal_stepsize=step,
        dual_stepsize=step,
        f=fidelity | first_order | second_order,
        g=None,
        operator=operator,
        initial_values=(image, torch.zeros_like(gradient(image)[0])),
        max_iterations=params.iterations,
    )
    return IData.from_tensor_and_kheader(result, kdata.header)
