"""Reference values for coil sensitivity estimation, prewhitening, ACS preparation, ROVir and RING."""

import sys
import warnings
from pathlib import Path

import torch
from dump import dump

# fixture scripts next to this one must not shadow installed packages of the same name
sys.path = [path for path in sys.path if Path(path).resolve() != Path(__file__).resolve().parent]

from einops import einsum  # noqa: E402
from mr2.algorithms import Ring, rovir  # noqa: E402
from mr2.algorithms.csm import espirit, inati, walsh  # noqa: E402
from mr2.data import CsmData, IData, IHeader, KData, KHeader, KNoise, KTrajectory, SpatialDimension  # noqa: E402
from mr2.data.traj_calculators import KTrajectoryRadial2D  # noqa: E402
from mr2.operators import FastFourierOp  # noqa: E402
from mr2.phantoms import EllipsePhantom  # noqa: E402
from mr2.phantoms.coils import birdcage_2d  # noqa: E402
from mr2.phantoms.phantom_elements import EllipseParameters  # noqa: E402

warnings.filterwarnings('ignore')
torch.manual_seed(0)
values = {}


def sub(x: torch.Tensor, step: int = 3) -> torch.Tensor:
    """Every `step`-th voxel in y and x keeps the fixture small."""
    return x[..., ::step, ::step]


# coil images of the ellipse phantom with birdcage sensitivities, shape (coils, z, y, x), and two "echoes" of them
matrix = SpatialDimension(1, 16, 16)
coil_img = (EllipsePhantom().image_space(matrix) * birdcage_2d(3, matrix))[0]
echoes = torch.stack([coil_img, 0.6j * coil_img.flip(-1)])
idata = IData(echoes, IHeader(resolution=SpatialDimension(1.0, 1.0, 1.0)))
values.update(
    walsh=sub(walsh(coil_img, 5)),
    walsh_pool=sub(walsh(echoes, SpatialDimension(1, 3, 5), align_phase=False, extrapolate=True, pool_dim=0)),
    inati=sub(inati(coil_img, 5)),
    inati_extrapolate=sub(inati(coil_img, 3, n_iterations=4, extrapolate=True)),
    csm_walsh=sub(CsmData.from_idata_walsh(idata, downsampled_size=8).data),
    csm_inati=sub(
        CsmData.from_idata_inati(idata, smoothing_width=3, n_iterations=5, downsampled_size=SpatialDimension(1, 8, 12)).data
    ),
)

# Cartesian k-space data that are undersampled outside of the lines -4, ..., 4
(kspace,) = FastFourierOp(dim=(-2, -1))(coil_img)
lines = torch.tensor([-8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6])
kdata = KData(
    KHeader(
        recon_matrix=SpatialDimension(1, 12, 12),
        encoding_matrix=matrix,
        recon_fov=SpatialDimension(1.0, 0.75, 0.75),
        encoding_fov=SpatialDimension(1.0, 1.0, 1.0),
    ),
    kspace[None, :, :, lines + 8],
    KTrajectory(torch.zeros(1, 1, 1, 1, 1), lines[None, None, None, :, None], torch.arange(-8, 8)[None, None, None, None, :]),
)
noise = torch.randn(3, 24, dtype=torch.complex64) + 0.5 * torch.randn(1, 24, dtype=torch.complex64)
values.update(
    acs_auto=sub(kdata.acs(), 2),
    acs_size=kdata.acs(SpatialDimension(1, 4, 6)),
    csm_espirit=sub(CsmData.from_kdata_espirit(kdata, kernel_width=4, singular_value_threshold=0.05).data),
    noise=noise,
    prewhitened=sub(kdata.prewhiten(noise, 2.0).data),
)

# ESPIRiT in 3D on an image grid whose largest axis is y
profile = torch.tensor([[1, 0.8 + 0.3j, 0.5, -0.2j], [0.3j, 1, 0.7 - 0.4j, 0.6]])
(kspace_3d,) = FastFourierOp()(coil_img[:2, :, ::2, ::2] * profile[:, :, None, None])
values['espirit_3d'] = sub(
    espirit(kspace_3d[:, :, 1:7, 1:7], SpatialDimension(4, 10, 8), kernel_width=3, crop_threshold=0.5, n_iterations=12), 2
)

# ROVir with the left half of the image as region of interest
roi = torch.arange(16).expand(1, 16, 16) < 8
values['rovir'] = rovir(coil_img, roi, n_compressed_coils=2).matrix.resolve_conj()

# RING for radial data that were acquired with gradient delays
DELAY = torch.tensor([[0.3, 0.05], [0.05, -0.2]])


def simulate_kdata(
    delay: torch.Tensor, n_spokes: int, k0_center: float = 128.0, reverse_odd: bool = False, n_k0: int = 256
) -> KData:
    """Multi-coil radial data acquired with gradient delays, but with the nominal trajectory."""
    k1_idx = torch.arange(n_spokes)[None, None, None, :, None]
    nominal = KTrajectoryRadial2D()(n_k0=n_k0, k0_center=torch.full((1, 1, 1, 1, 1), k0_center), k1_idx=k1_idx)
    ky, kx = nominal.ky / 2, nominal.kx / 2
    if reverse_odd:
        ky, kx = torch.where(k1_idx % 2 == 1, ky.flip(-1), ky), torch.where(k1_idx % 2 == 1, kx.flip(-1), kx)
    angle = k1_idx * KTrajectoryRadial2D().angle + torch.pi * (reverse_odd * k1_idx % 2)
    direction = torch.stack((angle.sin(), angle.cos()))
    acquired_ky, acquired_kx = torch.stack((ky, kx)) + einsum(delay, direction, 'shift yx, yx ... -> shift ...')
    data = torch.cat(
        [
            EllipsePhantom(
                [
                    EllipseParameters(center_x=x, center_y=y, radius_x=0.15, radius_y=0.1, intensity=1.0),
                    EllipseParameters(center_x=0.0, center_y=0.0, radius_x=0.3, radius_y=0.35, intensity=0.3),
                ]
            ).kspace(acquired_ky, acquired_kx)
            for x, y in ((0.2, 0.2), (-0.2, 0.2), (0.2, -0.2), (-0.2, -0.2))
        ],
        dim=1,
    )
    fov, size = SpatialDimension(0.01, 1.0, 1.0), SpatialDimension(1, n_k0 // 2, n_k0 // 2)
    header = KHeader(recon_fov=fov, encoding_fov=fov, encoding_matrix=size, recon_matrix=size)
    return KData(header, data, KTrajectory(nominal.kz, ky, kx))


radial = simulate_kdata(DELAY, 16)
ring = Ring(radial)
values.update(
    ring=ring.delay,
    ring_corrected_ky=ring(radial.traj).ky[..., ::64],
    ring_reversed=Ring(simulate_kdata(DELAY, 6, 100.3, True), n_intersections=3).delay,
)

# non-Cartesian data: gridded ACS and maps from the coil images of a direct reconstruction
radial = simulate_kdata(torch.zeros(2, 2), 24, 16.0, n_k0=32)
noise = KNoise(torch.cat([noise, 1j * noise[:1].flip(-1)])[None, :, None, None, :])
values.update(
    acs_radial=sub(radial.acs(), 2),
    acs_radial_size=sub(radial.acs(6), 2),
    csm_kdata_walsh=sub(CsmData.from_kdata_walsh(radial, noise, smoothing_width=3).data, 4),
    csm_kdata_inati=sub(CsmData.from_kdata_inati(radial, smoothing_width=3, n_iterations=3).data, 4),
)

dump('csm', **values)
