"""Shared settings and execution for one MR2 reconstruction."""

from dataclasses import dataclass, field, fields
from types import ModuleType

from mr2.data import IData, KData


def setting(default, **options):
    return field(default=default, metadata=options)


@dataclass(frozen=True)
class ReconstructionParams:
    device: str = setting("gpu", labels={"gpu": "WebGPU (CUDA)", "cpu": "CPU (Wasm)"})
    trajectory_calculator: str = setting(
        "cartesian",
        title="Trajectory",
        labels={
            "cartesian": "Cartesian",
            "stored": "From file",
            "radial": "Radial 2D",
            "pulseq": "Pulseq (.seq)",
        },
    )
    csm_algorithm: str = setting(
        "walsh",
        title="Coil combination",
        labels={"walsh": "Walsh", "none": "Separate coils"},
    )


def read_measurement(path, trajectory, noise=None, pulseq=None):
    from pathlib import Path

    from mr2.data import KNoise
    from mr2.data.traj_calculators import (
        KTrajectoryCartesian,
        KTrajectoryIsmrmrd,
        KTrajectoryPulseq,
        KTrajectoryRadial2D,
    )

    if Path(path).suffix.lower() == ".mr2":
        calculator = None
    elif trajectory == "pulseq":
        calculator = KTrajectoryPulseq(pulseq)
    else:
        calculator = {
            "cartesian": KTrajectoryCartesian,
            "stored": KTrajectoryIsmrmrd,
            "radial": KTrajectoryRadial2D,
        }[trajectory]()
    kdata = KData.from_file(path, calculator)
    if noise is not None:
        # Pool noise acquisitions into one covariance estimate across batches.
        samples = KNoise.from_file(noise).data.movedim(-4, 0).flatten(1)
        coils = kdata.data.shape[-4]
        if samples.shape[0] != coils:
            raise ValueError(f"Noise measurement must have {coils} coils")
        if samples.shape[1] < coils or not samples.isfinite().all():
            raise ValueError("Noise has insufficient or non-finite samples")
        kdata = kdata.prewhiten(samples)
    return kdata


def prepare(recon, kdata: KData, params: ReconstructionParams):
    device = "cuda" if params.device == "gpu" else "cpu"
    recon = recon.to(device)
    kdata.data = kdata.data.to(device)
    if params.csm_algorithm == "walsh" and kdata.data.shape[-4] > 1:
        recon.recalculate_csm(kdata)
    return recon


def solve(recon, kdata: KData, params: ReconstructionParams) -> IData:
    return prepare(recon, kdata, params)(kdata)


def method(key, source):
    module = ModuleType(key)
    exec(compile(source, f"{key}.py", "exec"), module.__dict__)
    return validate(module)


def validate(module):
    params = getattr(module, "Params", None)
    if (
        not callable(getattr(module, "run", None))
        or not isinstance(params, type)
        or not issubclass(params, ReconstructionParams)
    ):
        raise TypeError(
            "Define Params derived from ReconstructionParams and a run function."
        )
    return module


def describe(key, source):
    return describe_module(method(key, source))


def describe_module(module):
    key = module.__name__
    if not isinstance(getattr(module, "name", None), str) or not module.name.strip():
        raise ValueError("Give the method a name.")
    params = module.Params()
    settings = []
    defaults = {"algorithm": key}
    for item in fields(params):
        value = getattr(params, item.name)
        if type(value) not in (str, int, float, bool) or item.name == "algorithm":
            raise ValueError(
                f"Invalid parameter {item.name!r}. Use a non-reserved name and a str, int, float or bool default."
            )
        defaults[item.name] = value
        info = dict(item.metadata)
        if "labels" in info:
            info["enum"] = list(info["labels"])
        settings.append(
            dict(
                key=item.name,
                type={str: "string", int: "integer", float: "number", bool: "boolean"}[
                    type(value)
                ],
                title=info.pop("title", item.name.replace("_", " ").capitalize()),
                group="preprocessing"
                if item.name in ReconstructionParams.__annotations__
                else "solver",
                default=value,
                **info,
            )
        )
    return dict(
        id=key,
        name=module.name,
        description=module.__doc__ or "",
        fields=settings,
        default_params=defaults,
    )


def initial_image(kdata, params):
    """Build the encoding operator and initialize PDHG with five CG steps."""
    from mr2.algorithms.optimizers import cg
    from mr2.algorithms.reconstruction import DirectReconstruction

    recon = prepare(DirectReconstruction(kdata, csm=None), kdata, params)
    op = recon.fourier_op
    if recon.csm_op is not None:
        op = op @ recon.csm_op
    (rhs,) = op.H(kdata.data)
    (image,) = cg(op.gram, rhs, max_iterations=5)
    dims = (-2, -1) if image.shape[-3] == 1 else (-3, -2, -1)
    return op, image, dims
