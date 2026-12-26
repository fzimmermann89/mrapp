"""Reference values for the reconstructions."""

import sys
import warnings
from pathlib import Path

import torch
from dump import dump

# fixture scripts next to this one must not shadow installed packages of the same name
sys.path = [path for path in sys.path if Path(path).resolve() != Path(__file__).resolve().parent]

from mr2.algorithms.reconstruction import (  # noqa: E402
    DirectReconstruction,
    GaussianSplatReconstruction,
    GrappaReconstruction,
    LowRankReconstruction,
    PlugAndPlayReconstruction,
    RegularizedIterativeSENSEReconstruction,
    TotalVariationRegularizedReconstruction,
)
from mr2.data import CsmData, IHeader, KData, KHeader, KNoise, KTrajectory, SpatialDimension  # noqa: E402
from mr2.data.traj_calculators import KTrajectoryCartesian, KTrajectoryIsmrmrd, KTrajectoryRadial2D  # noqa: E402
from mr2.operators import FastFourierOp, FiniteDifferenceOp, FourierOp  # noqa: E402
from mr2.phantoms import EllipsePhantom  # noqa: E402
from mr2.phantoms.coils import birdcage_2d  # noqa: E402
from mr2.phantoms.phantom_elements import EllipseParameters  # noqa: E402

warnings.filterwarnings('ignore')
torch.manual_seed(0)
FOLDER = Path(__file__).parent
values = {}


def sub(x: torch.Tensor, step: int = 3) -> torch.Tensor:
    """Every `step`-th voxel in y and x keeps the fixture small."""
    return x[..., ::step, ::step]


def cartesian_kdata(image: torch.Tensor, lines: list[int], recon: int) -> KData:
    """Cartesian k-space data `(*other, coils, 1, lines, n)` of coil images with the phase encoding lines `lines`."""
    n = image.shape[-1]
    (kspace,) = FastFourierOp(dim=(-2, -1))(image)
    header = KHeader(
        recon_matrix=SpatialDimension(1, recon, recon),
        encoding_matrix=SpatialDimension(1, n, n),
        recon_fov=SpatialDimension(1.0, recon / n, recon / n),
        encoding_fov=SpatialDimension(1.0, 1.0, 1.0),
    )
    ky = torch.tensor(lines)
    traj = KTrajectory(
        torch.zeros(1, 1, 1, 1, 1), ky[None, None, None, :, None], torch.arange(-n // 2, n // 2)[None, None, None, None, :]
    )
    return KData(header, kspace[..., ky + n // 2, :], traj)


def radial_kdata(n_spokes: int = 24, n_k0: int = 32) -> KData:
    """Radial data of four coils that see different ellipses."""
    k1_idx = torch.arange(n_spokes)[None, None, None, :, None]
    nominal = KTrajectoryRadial2D()(n_k0=n_k0, k0_center=torch.full((1, 1, 1, 1, 1), n_k0 / 2), k1_idx=k1_idx)
    ky, kx = nominal.ky / 2, nominal.kx / 2
    data = torch.cat(
        [
            EllipsePhantom(
                [
                    EllipseParameters(center_x=x, center_y=y, radius_x=0.15, radius_y=0.1, intensity=1.0),
                    EllipseParameters(center_x=0.0, center_y=0.0, radius_x=0.3, radius_y=0.35, intensity=0.3),
                ]
            ).kspace(ky, kx)
            for x, y in ((0.2, 0.2), (-0.2, 0.2), (0.2, -0.2), (-0.2, -0.2))
        ],
        dim=1,
    )
    fov, size = SpatialDimension(0.01, 1.0, 1.0), SpatialDimension(1, n_k0 // 2, n_k0 // 2)
    header = KHeader(recon_fov=fov, encoding_fov=fov, encoding_matrix=size, recon_matrix=size)
    return KData(header, data, KTrajectory(nominal.kz, ky, kx))


matrix = SpatialDimension(1, 16, 16)
maps = birdcage_2d(3, matrix)[0]
coil_img = EllipsePhantom().image_space(matrix)[0] * maps
noise = torch.randn(4, 24, dtype=torch.complex64) + 0.5 * torch.randn(1, 24, dtype=torch.complex64)
values['noise'] = noise
LINES = [-8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6]

# direct and iterative SENSE reconstructions of radial data
radial = radial_kdata()
knoise = KNoise(noise[None, :, None, None, :])
direct = DirectReconstruction(radial, noise=knoise)
start = RegularizedIterativeSENSEReconstruction(
    fourier_op=FourierOp.from_kdata(radial),
    csm=direct.csm_op,
    n_iterations=4,
    regularization_weight=0.1,
    regularization_op=FiniteDifferenceOp((-2, -1)),
)
values.update(
    direct=sub(direct(radial).data),
    direct_coils=sub(DirectReconstruction(radial, csm=None)(radial).data),
    sense=sub(RegularizedIterativeSENSEReconstruction(radial, n_iterations=6)(radial).data),
    sense_regularized=sub(
        RegularizedIterativeSENSEReconstruction(
            radial, noise=knoise, n_iterations=6, regularization_weight=0.5, regularization_data=0.2
        )(radial).data
    ),
    sense_operator=sub(start(radial).data),
)

# total variation and plug-and-play reconstructions of undersampled Cartesian data
cartesian = cartesian_kdata(coil_img[None], LINES, 12)
csm = CsmData(maps[None, :, :, 2:14, 2:14], IHeader(resolution=SpatialDimension(1.0, 1.0, 1.0)))
tv = TotalVariationRegularizedReconstruction(
    cartesian, max_iterations=400, regularization_dim=(-2, -1), regularization_weight=(0.02, 0.05)
)
pnp = PlugAndPlayReconstruction(
    cartesian,
    csm=csm,
    noise=KNoise(noise[None, :3, None, None, :]),
    denoiser=lambda x: 0.8 * x + 0.2 * x.flip(-1),
    tau=1.0,
    max_iterations=10,
    cg_max_iterations=20,
)
values.update(tv=sub(tv(cartesian).data), pnp=sub(pnp(cartesian).data))

# low-rank reconstructions of a series of three frames
frames = torch.stack([a * coil_img + b * coil_img.flip(-1) for a, b in ((1.0, 0.0), (0.7, 0.3j), (0.4j, 0.8))])
series = cartesian_kdata(frames, LINES, 12)
global_recon = LowRankReconstruction(series, csm=csm, series_dim=0, regularization_weight=0.5, max_iterations=300)
local_recon = LowRankReconstruction(
    series, csm=csm, series_dim=-5, regularization_weight=0.1, patch_size=(5, 5), stride=(3, 3), max_iterations=300
)
values.update(lowrank=sub(global_recon(series).data), lowrank_local=sub(local_recon(series).data))

# GRAPPA with every second line and a calibration region of eight lines
regular = cartesian_kdata(coil_img[None], list(range(-8, 8, 2)), 16)
(kspace,) = FastFourierOp(dim=(-2, -1))(coil_img)
acs = kspace[..., 4:12, :]
grappa = GrappaReconstruction(regular, acs, (1, 3, 5), csm=None)
pattern = torch.zeros(1, 3, 5, dtype=torch.bool)
pattern[0, ::2, 1:4] = True
values.update(
    grappa_kspace=grappa.interpolate(regular)[..., ::3, ::3],
    grappa=sub(grappa(regular).data),
    grappa_combined=sub(GrappaReconstruction(regular, acs, (1, 3, 5), regularization=0.1)(regular).data),
    grappa_kernel=GrappaReconstruction.calibrate(acs, pattern, regularization=1e-3),
    grappa_n_patterns=torch.tensor(len(grappa.kernels)),
)

# Gaussian blobs, as many as voxels, which makes the sampled centers a permutation of all voxels
small = SpatialDimension(1, 8, 8)
(kspace,) = FastFourierOp(dim=(-2, -1))(EllipsePhantom().image_space(small)[0] * birdcage_2d(2, small)[0])
fov = SpatialDimension(1.0, 1.0, 1.0)
full = KData(KHeader(small, small, fov, fov), kspace[None], KTrajectoryCartesian.fullysampled(small))
splat = {'n_gaussians': 64, 'max_iterations': 40, 'seed': 0}
values.update(
    splat=GaussianSplatReconstruction(full, csm=None, **splat)(full).data,
    splat_analytic=GaussianSplatReconstruction(full, csm=None, analytic=True, **splat)(full).data,
    splat_combined=GaussianSplatReconstruction(full, **splat)(full).data,
)

# reconstructions of ISMRMRD files
for name, trajectory in (('cartesian', KTrajectoryCartesian()), ('radial', KTrajectoryIsmrmrd())):
    kdata = KData.from_file(FOLDER / f'ismrmrd_{name}.h5', trajectory)
    print(name, kdata.data.shape, kdata.header.recon_matrix)
    values[f'file_{name}_direct'] = sub(DirectReconstruction(kdata)(kdata).data, 2)
    values[f'file_{name}_sense'] = sub(RegularizedIterativeSENSEReconstruction(kdata, n_iterations=4)(kdata).data, 2)

dump('reconstruction', **values)
