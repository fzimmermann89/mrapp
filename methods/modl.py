"""Alternate the fastMRI MoDL residual CNN with eight data consistency solves."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from reconstruction import ReconstructionParams, initial_image, setting

if TYPE_CHECKING:
    from mr2.data import IData, KData

name = "MoDL"
assets = ("modl-fastmri.f32",)


@dataclass(frozen=True)
class Params(ReconstructionParams):
    cg_iterations: int = setting(4, minimum=1, title="CG iterations per step")


def run(kdata: "KData", params: Params) -> "IData":
    from modl import MoDL
    from mr2.algorithms.optimizers import cg
    from mr2.data import IData

    op, image, _ = initial_image(kdata, params)
    model = MoDL.from_bytes(Path("modl-fastmri.f32").read_bytes()).to(image.device)
    scale = image.abs().square().mean().sqrt().clamp_min(1e-8)
    (rhs,) = op.H(kdata.data)
    gram = op.gram
    # Per-iteration weights exported with the shared fastMRI denoiser.
    for weight in (0.2973, 0.3269, 0.3176, 0.3193, 0.3268, 0.3258, 0.3559, 0.5012):
        prior = model.denoise(image / scale) * scale
        (image,) = cg(
            lambda x, w=weight: (gram(x)[0] + w * x,),
            rhs + weight * prior,
            initial_value=image,
            max_iterations=params.cg_iterations,
            tolerance=0,
        )
    return IData.from_tensor_and_kheader(image, kdata.header)
