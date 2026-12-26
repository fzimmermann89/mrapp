"""Reference values for the data classes: rotations, k-space data, trajectories and headers."""

import sys
import warnings
from pathlib import Path

import torch
from dump import dump

# fixture scripts next to this one must not shadow installed packages of the same name
sys.path = [path for path in sys.path if Path(path).resolve() != Path(__file__).resolve().parent]

from ismrmrd import xsd  # noqa: E402
from mr2.data import AcqInfo, IData, KData, KHeader, KTrajectory, Rotation, SpatialDimension  # noqa: E402
from mr2.data.AcqInfo import AcqIdx  # noqa: E402
from mr2.data.ismrmrd_header import make_header  # noqa: E402
from mr2.data.traj_calculators import (  # noqa: E402
    KTrajectoryCartesian,
    KTrajectoryIsmrmrd,
    KTrajectoryRadial2D,
    KTrajectoryRpe,
    KTrajectorySpiral2D,
    KTrajectorySunflowerGoldenRpe,
)

warnings.filterwarnings('ignore')
torch.manual_seed(0)
FOLDER = Path(__file__).parent
values = {}

# rotations: conversions, composition, application and statistics
quat, quat2 = torch.randn(3, 4), torch.randn(3, 4)
rotvec, angles, vectors = torch.randn(3, 3), torch.rand(3, 3) * 2 - 1, torch.randn(3, 3)
mask = torch.tensor([True, False, True])
weights = torch.rand(3) + 0.1
r, r2 = Rotation.from_quat(quat), Rotation.from_quat(quat2)
improper = Rotation.from_quat(quat, reflection=mask)
inverted = Rotation.from_quat(quat, inversion=mask)
values.update(quat=quat, quat2=quat2, rotvec=rotvec, angles=angles, vectors=vectors, weights=weights)
values.update(
    rot_matrix=r.as_matrix(),
    rot_rotvec=r.as_rotvec(),
    rot_rotvec_deg=r.as_rotvec(degrees=True),
    rot_quat=r.as_quat(canonical=True),
    rot_from_rotvec=Rotation.from_rotvec(rotvec).as_quat(canonical=True),
    rot_from_matrix=Rotation.from_matrix(r.as_matrix()).as_quat(canonical=True),
    rot_compose=(r @ r2).as_matrix(),
    rot_apply=r(vectors),
    rot_apply_inverse=r(vectors, inverse=True),
    rot_apply_broadcast=r[:, None](vectors[None, :2]),
    rot_inv=r.inv().as_matrix(),
    rot_pow=(r**2.5).as_matrix(),
    rot_pow_negative=(r**-2).as_quat(canonical=True),
    rot_magnitude=r.magnitude(),
    rot_mean=r.mean().as_matrix(),
    rot_mean_weighted=Rotation.from_quat(torch.stack([quat, quat2])).mean(weights=weights, dim=0).as_matrix(),
    rot_improper_matrix=improper.as_matrix(),
    rot_improper_apply=improper(vectors),
    rot_improper_compose=(improper @ r2)(vectors),
    rot_improper_from_matrix=Rotation.from_matrix(improper.as_matrix()).as_matrix(),
    rot_improper_quat=improper.as_quat(canonical=True, improper='reflection')[0],
    rot_improper_rotvec=improper.as_rotvec(improper='inversion')[0],
    rot_inverted_apply=inverted(vectors),
    rot_reflect=r.reflect()(vectors),
    rot_invert_axes=r.invert_axes()(vectors),
    rot_approx_equal=r.approx_equal(Rotation.from_rotvec(r.as_rotvec() * 1.0001), atol=1e-2),
    rot_concatenate=Rotation.concatenate([r, r2[:1]]).as_matrix(),
)
for seq in ('xyz', 'zyx', 'ZXZ', 'yxy'):
    values[f'rot_as_euler_{seq}'] = r.as_euler(seq)
    values[f'rot_from_euler_{seq}'] = Rotation.from_euler(seq, angles).as_quat(canonical=True)
values['rot_from_euler_deg'] = Rotation.from_euler('z', angles[:, :1] * 50, degrees=True).as_matrix()
directions = r.as_directions()
values['rot_directions'] = torch.stack([torch.stack(d.zyx, -1) for d in directions])
values['rot_from_directions'] = Rotation.from_directions(*directions).as_matrix()
target = r[0](vectors) + 0.05 * torch.randn(3, 3)
aligned, rssd, sensitivity = Rotation.align_vectors(target, vectors, weights=weights, return_sensitivity=True)
values.update(align_target=target, align_matrix=aligned.as_matrix(), align_rssd=rssd, align_sensitivity=sensitivity)

# k-space data built from tensors with short decimal representations: indexing, concatenation, rearranging and removal of oversampling
n_other, n_coils, n_k2, n_k1, n_k0 = 2, 2, 2, 4, 4
k1 = torch.stack([torch.arange(n_k1), torch.arange(n_k1).flip(0)])[:, None, None, :, None]
k2 = torch.arange(n_k2)[None, None, :, None, None]
kdata = KData(
    header=KHeader(
        recon_matrix=SpatialDimension(n_k2, n_k1, n_k0 // 2),
        encoding_matrix=SpatialDimension(n_k2, n_k1, n_k0),
        recon_fov=SpatialDimension(0.1, 0.2, 0.3),
        encoding_fov=SpatialDimension(0.1, 0.2, 0.6),
        acq_info=AcqInfo(idx=AcqIdx(k1=k1, k2=k2, repetition=torch.arange(n_other)[:, None, None, None, None])),
    ),
    data=torch.complex(*torch.randint(-9, 10, (2, n_other, n_coils, n_k2, n_k1, n_k0)).float()),
    traj=KTrajectory(
        kz=k2 - n_k2 // 2,
        ky=torch.randint(-8, 8, (n_other, 1, 1, n_k1, 1)) / 4,
        kx=torch.arange(n_k0)[None, None, None, None, :] - n_k0 // 2,
    ),
)
values.update(kdata_data=kdata.data, kdata_ky=kdata.traj.ky)


def add(name: str, obj: KData) -> None:
    """Store the data, the trajectory and the phase encoding indices of a k-space data object."""
    idx = obj.header.acq_info.idx
    values.update(
        {
            f'{name}_data': obj.data,
            f'{name}_kz': obj.traj.kz,
            f'{name}_ky': obj.traj.ky,
            f'{name}_kx': obj.traj.kx,
            f'{name}_k1': idx.k1,
            f'{name}_k2': idx.k2,
        }
    )


add('index_int', kdata[1])
add('index_slice', kdata[:, 1:, :, ::2, 1:4:2])
add('index_ellipsis', kdata[..., -1, :3])
add('index_new', kdata[None, 0])
add('index_vectorized', kdata[:, :, :, [0, 2, 3]])
add('index_vectorized_2d', kdata[:, torch.tensor([[0, 1], [1, 1]])])
add('index_vectorized_multi', kdata[[0, 1, 1], :, :, [1, 3, 0]])
add('index_mask', kdata[:, :, :, torch.tensor([True, False, True, True])])
add('index_mask_2d', kdata[:, :, torch.tensor([[True, False, True, True], [False, False, True, False]])])
add('concatenate_other', kdata.concatenate(kdata[1], dim=0))
add('concatenate_k1', kdata.concatenate(kdata[..., :2, :], dim=-2))
add('stack', kdata.stack(kdata))
add('rearrange', kdata.rearrange('other coils k2 k1 k0 -> k1 coils k2 other k0'))
add('rearrange_split', kdata.rearrange('other coils k2 (k1a k1b) k0 -> other k1a coils k2 k1b k0', k1b=2))
add('swapdims', kdata.swapdims(0, 3))
add('squeeze', kdata[1].squeeze(0))
for i, part in enumerate(kdata.split(-2, size=2, overlap=1)):
    add(f'split_{i}', part)
add('split_dilation', kdata.split(-1, size=2, overlap=1, dilation=2)[-1])
add('remove_os', kdata.remove_readout_os())
add('select_subset', kdata.select_other_subset(torch.tensor([1]), 'repetition'))
values['compress_coils'] = kdata.compress_coils(1).data.abs().square().sum(1)
values['apodize_hann'] = kdata.apodize(3.0).data.sum((0, 1))
values['apodize_gaussian'] = kdata.apodize(SpatialDimension(2.0, 3.0, 4.0), window='gaussian').data.sum((0, 1))
values['apodize_radial'] = kdata.apodize(radial=True).data.sum((0, 1))

# trajectory calculators and detection of the trajectory type
k1_idx = torch.arange(6)[None, None, None, :, None]
k2_idx = torch.arange(4)[None, None, :, None, None]
reverse = (torch.arange(6) % 2 == 1)[None, None, None, :]
enc = SpatialDimension(4, 6, 8)
common = {'n_k0': 8, 'k0_center': 4, 'k1_idx': k1_idx, 'k1_center': 3, 'k2_idx': k2_idx, 'k2_center': 2}
trajectories = {
    'cartesian': KTrajectoryCartesian()(**common, reversed_readout_mask=reverse),
    'cartesian_full': KTrajectoryCartesian.fullysampled(enc),
    'uniform': KTrajectoryCartesian.uniform_undersampling(SpatialDimension(1, 12, 8), acceleration=3, n_center=4),
    'radial': KTrajectoryRadial2D()(n_k0=8, k0_center=4, k1_idx=k1_idx),
    'radial_reversed': KTrajectoryRadial2D(angle=0.3)(n_k0=8, k0_center=3, k1_idx=k1_idx, reversed_readout_mask=reverse),
    'rpe': KTrajectoryRpe(angle=0.4)(**common),
    'rpe_shift': KTrajectoryRpe(angle=0.4, shift_between_rpe_lines=(0, 0.5, 0.25))(**common, reversed_readout_mask=reverse),
    'sunflower': KTrajectorySunflowerGoldenRpe()(**common),
    'spiral': KTrajectorySpiral2D()(n_k0=12, k1_idx=k1_idx[..., :3, :], encoding_matrix=SpatialDimension(1, 8, 8)),
    'spiral_density': KTrajectorySpiral2D(fov=0.3, angle=2.0, acceleration_per_interleave=4.0, density_factor=1.5, max_gradient=0.03, max_slewrate=80)(
        n_k0=12, k1_idx=k1_idx[..., :3, :], encoding_matrix=SpatialDimension(1, 8, 8)
    ),
}
for name, traj in trajectories.items():
    values.update({f'traj_{name}_kz': traj.kz, f'traj_{name}_ky': traj.ky, f'traj_{name}_kx': traj.kx})
    values[f'traj_{name}_types'] = torch.tensor(
        [[t.value for t in traj.type_along_kzyx], [t.value for t in traj.type_along_k210]]
    )
stacked = torch.stack([trajectories['radial'].ky, trajectories['radial'].kx, torch.zeros(1, 1, 1, 6, 8)])
from_tensor = KTrajectory.from_tensor(stacked, axes_order='yxz', scaling_matrix=SpatialDimension(1, 32, 16))
values.update(traj_from_tensor_ky=from_tensor.ky, traj_from_tensor_kx=from_tensor.kx, traj_from_tensor_kz=from_tensor.kz)

# header from an ISMRMRD header
system = xsd.acquisitionSystemInformationType(systemVendor='vendor', systemModel='model')
ismrmrd_header = make_header(
    system=system,
    frequency_hz=123456789,
    matrix=(8, 6, 4),
    fov_mm=(200.0, 150.0, 100.0),
    encoding_matrix=(16, 6, 4),
    encoding_fov_mm=(400.0, 150.0, 100.0),
    encoding_counts=(6, 4),
    centers=(3, 2),
)
ismrmrd_header.sequenceParameters = xsd.sequenceParametersType(TR=[8.5, 2000.0], TE=[1.2], flipAngle_deg=[12.0, 180.0])
kheader = KHeader.from_ismrmrd(ismrmrd_header, AcqInfo())
values.update(
    header_recon_matrix=torch.tensor(kheader.recon_matrix.zyx),
    header_recon_fov=torch.tensor(kheader.recon_fov.zyx),
    header_encoding_matrix=torch.tensor(kheader.encoding_matrix.zyx),
    header_encoding_fov=torch.tensor(kheader.encoding_fov.zyx),
    header_tr=torch.as_tensor(kheader.tr),
    header_te=torch.as_tensor(kheader.te),
    header_fa=torch.as_tensor(kheader.fa),
    header_frequency=torch.tensor(float(kheader.lamor_frequency_proton)),
)

# k-space data from ISMRMRD files
cartesian = KData.from_file(FOLDER / 'ismrmrd_cartesian.h5', KTrajectoryCartesian())
radial = KData.from_file(FOLDER / 'ismrmrd_radial.h5', KTrajectoryIsmrmrd())
for name, obj in (('cartesian', cartesian), ('radial', radial)):
    info = obj.header.acq_info
    values.update(
        {
            f'file_{name}_data': obj.data[:, ::2, :, ::2, ::4],
            f'file_{name}_kz': obj.traj.kz,
            f'file_{name}_ky': obj.traj.ky[..., ::2],
            f'file_{name}_kx': obj.traj.kx[..., ::2],
            f'file_{name}_k1': info.idx.k1,
            f'file_{name}_repetition': info.idx.repetition,
            f'file_{name}_time': info.acquisition_time_stamp,
            f'file_{name}_position': torch.stack(info.position.zyx),
            f'file_{name}_orientation': info.orientation.as_matrix(),
            f'file_{name}_matrix': torch.tensor([*obj.header.encoding_matrix.zyx, *obj.header.recon_matrix.zyx]),
            f'file_{name}_fov': torch.tensor([*obj.header.encoding_fov.zyx, *obj.header.recon_fov.zyx]),
        }
    )
idata = IData.from_tensor_and_kheader(cartesian.data[..., :8], cartesian.header)
values.update(
    idata_rss=idata.rss()[..., ::2, ::2],
    idata_time=idata.header.acquisition_time_stamp,
    idata_repetition=idata.header.idx.repetition,
    idata_resolution=torch.tensor(idata.header.resolution.zyx),
    idata_index_time=idata[1].header.acquisition_time_stamp,
)
values['file_cartesian_remove_os'] = cartesian.remove_readout_os().data[:1, :1, :, ::2]

dump('data', **values)
