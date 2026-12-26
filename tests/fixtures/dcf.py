"""Reference values for density compensation, partial Fourier reconstruction and file reading."""

from pathlib import Path

import torch
from dump import dump
from mr2.algorithms.dcf import dcf_1d, dcf_2d3d_voronoi, dcf_pipe
from mr2.algorithms.partial_fourier import homodyne, pocs
from mr2.data import DcfData, KData, KNoise, KTrajectory, SpatialDimension
from mr2.data.traj_calculators import KTrajectoryCartesian

torch.manual_seed(0)
values = {}

# trajectories as (directions, 1, k1, k0): 2D radial with a repeated centre, 2D spiral, 3D radial with close points
radius = torch.linspace(-8, 8, 13)
angle = torch.arange(10) * torch.pi / 10
radial = torch.stack([radius * torch.sin(angle[:, None]), radius * torch.cos(angle[:, None])])[:, None]
turns = torch.linspace(0, 1, 150) ** 0.7
spiral = 12 * turns * torch.stack([torch.sin(12 * torch.pi * turns), torch.cos(12 * torch.pi * turns)])
spiral = spiral.reshape(2, 1, 3, 50)
direction = torch.nn.functional.normalize(torch.randn(3, 24, 1), dim=0)
radial3d = (direction * torch.linspace(0.5, 6, 8))[:, None]
radial3d[:, 0, 1, 2] = radial3d[:, 0, 0, 2] + torch.tensor([3e-7, 0, 0])
radial3d[:, 0, 5, 4] = radial3d[:, 0, 3, 4]
line = torch.tensor([0.5, -1.0, 2.0, 0.5, 4.0, 3.5, -1.0, 0.5, 7.0, -3.0])
values.update(radial=radial, spiral=spiral, radial3d=radial3d, line=line)

values['voronoi_line'] = dcf_1d(line)
values['voronoi_pair'] = dcf_1d(line[1:3])
values['voronoi_radial'] = dcf_2d3d_voronoi(radial)
values['voronoi_spiral'] = dcf_2d3d_voronoi(spiral)
values['voronoi_radial3d'] = dcf_2d3d_voronoi(radial3d)
values['pipe_radial'] = dcf_pipe(radial, (16, 16))
values['pipe_spiral'] = dcf_pipe(spiral, (24, 24), n_iterations=4, oversampling=1.45)
values['pipe_radial3d'] = dcf_pipe(radial3d, (12, 12, 12), n_iterations=3)
values['pipe_line'] = dcf_pipe(line[None], (9,), n_iterations=5)

# stack of stars with two different rotations: Cartesian along kz, radial in ky and kx
kz = torch.tensor([-2.0, -1.0, 0.5, 1.0]).reshape(1, 1, 4, 1, 1)
rotated = torch.stack([radial, radial.flip(0)])
stack_of_stars = KTrajectory(kz, rotated[:, 0, :, None], rotated[:, 1, :, None])
values['data_voronoi'] = DcfData.from_traj_voronoi(stack_of_stars).data.expand(2, 1, 4, 10, 13)[..., ::2, ::2, ::2]
data_pipe = DcfData.from_traj_pipe(stack_of_stars, SpatialDimension(4, 16, 16), n_iterations=5)
values['data_pipe'] = data_pipe.data[..., ::2, ::2, ::2]

# partial Fourier along the last axis (odd size, upper part acquired) and along the first axis (even size, lower part)
kspace = torch.randn(2, 1, 6, 7, dtype=torch.complex64)
mask_high = (torch.arange(7) >= 2).reshape(1, 1, 1, 7)
mask_low = (torch.arange(6) <= 4).reshape(1, 1, 6, 1)
values['pf_kspace'] = kspace
values['pf_pocs_high'] = pocs(kspace, mask_high, (-2, -1), -1, n_iterations=4)
values['pf_homodyne_high'] = homodyne(kspace, mask_high, (-2, -1), -1)
values['pf_pocs_low'] = pocs(kspace, mask_low, (-2,), 2)
values['pf_homodyne_low'] = homodyne(kspace, mask_low, (-2,), 2)

# file reading and partial Fourier completion of k-space data without the first two phase encoding lines
filename = Path(__file__).parent / 'ismrmrd_cartesian.h5'
kdata = KData.from_file(filename, KTrajectoryCartesian())[..., 2:, :]
for method in ('pocs', 'homodyne'):
    completed = kdata.partial_fourier(-2, method, n_iterations=3)
    values[f'kdata_{method}'] = completed.data[0, ::2, 0, :, ::4]
values['kdata_k1'] = completed.header.acq_info.idx.k1.flatten()
values['kdata_ky'] = completed.traj.ky.flatten()
values['kdata_time'] = completed.header.acq_info.acquisition_time_stamp[0].flatten()
values['knoise'] = KNoise.from_file(filename).data[:, :, 0, 0, ::4]

dump('dcf', **values)
