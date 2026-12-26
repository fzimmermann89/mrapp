"""Reference values for the Fourier operators of sampled k-space."""

import numpy as np
import torch
from dump import dump
from mr2.data import KTrajectory, SpatialDimension
from mr2.operators import CartesianSamplingOp, FastFourierOp, FourierOp, NonUniformFastFourierOp
from mr2.operators.B0InformedFourierOp import ConjugatePhaseFourierOp, MultiFrequencyFourierOp, TimeSegmentedFourierOp


def pattern(shape: tuple[int, ...], seed: float) -> torch.Tensor:
    """Complex values that the TypeScript test reproduces."""
    i = np.arange(np.prod(shape), dtype=np.float64)
    return torch.tensor(np.sin(1.1 * i + seed) + 1j * np.cos(0.7 * i + seed * seed)).reshape(shape)


def pick(x: torch.Tensor, n: int = 48) -> torch.Tensor:
    """About `n` evenly spaced values."""
    return x.flatten()[:: max(1, x.numel() // n)]


def radial(n_other: int, n_spokes: int, n_samples: int, spacing: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Golden angle radial trajectory (ky, kx) with shape (other, 1, 1, spokes, samples)."""
    other, spoke, sample = np.meshgrid(np.arange(n_other), np.arange(n_spokes), np.arange(n_samples), indexing='ij')
    angle = 2.39996 * (spoke + 3 * other)
    radius = (sample - n_samples / 2) * spacing
    shape = (n_other, 1, 1, n_spokes, n_samples)
    return torch.tensor(radius * np.sin(angle)).reshape(shape), torch.tensor(radius * np.cos(angle)).reshape(shape)


def wave(n: int, amplitude: float, frequency: float, phase: float) -> torch.Tensor:
    return torch.tensor(amplitude * np.sin(frequency * np.arange(n) + phase))


values = {}
zero = torch.zeros(1, 1, 1, 1, 1, dtype=torch.float64)

# NUFFT along two directions, trajectory changes along other
ky, kx = radial(2, 8, 32, 0.8)
nufft2d = NonUniformFastFourierOp(('y', 'x'), [24, 20], [32, 28], KTrajectory(zero, ky, kx))
img2d = pattern((2, 2, 1, 24, 20), 0.5)
values['nufft2d_forward'] = pick(nufft2d(img2d)[0])
values['nufft2d_adjoint'] = pick(nufft2d.adjoint(pattern((2, 2, 1, 8, 32), 1.5))[0])
values['nufft2d_gram'] = pick(nufft2d.gram(img2d)[0])
weight = pattern((2, 1, 1, 8, 32), 2.5).real.abs()
values['nufft2d_weighted_gram'] = pick(nufft2d.toeplitz(weight)(img2d)[0])
basis = pattern((2, 2), 3.5)
values['nufft2d_subspace_gram'] = pick(nufft2d.toeplitz(subspace=basis)(img2d)[0])

# NUFFT along three directions
traj3d = KTrajectory(*(wave(192, a, f, p).reshape(1, 1, 1, 12, 16) for a, f, p in ((5, 0.9, 0.1), (4, 1.3, 1), (6, 0.37, 2))))
nufft3d = NonUniformFastFourierOp(('z', 'y', 'x'), [12, 10, 14], [12, 10, 14], traj3d)
values['nufft3d_forward'] = pick(nufft3d(pattern((2, 12, 10, 14), 0.5))[0])
values['nufft3d_adjoint'] = pick(nufft3d.adjoint(pattern((2, 1, 12, 16), 1.5))[0])

# NUFFT along one direction
traj1d = KTrajectory(zero, zero, wave(20, 7, 0.5, 0.3).reshape(1, 1, 1, 1, 20))
nufft1d = NonUniformFastFourierOp(('x',), [16], [18], traj1d)
values['nufft1d_forward'] = pick(nufft1d(pattern((2, 3, 4, 16), 0.5))[0])
values['nufft1d_adjoint'] = pick(nufft1d.adjoint(pattern((2, 3, 4, 20), 1.5))[0])

# Cartesian sampling: undersampled with a repeated line, changing along other, partial coverage along kx
ky = torch.tensor([[-5.0, -3, -1, 0, 2, 4], [-4, -2, -1, 1, 1, 3]], dtype=torch.float64).reshape(2, 1, 1, 6, 1)
kx = torch.arange(-4.0, 4, dtype=torch.float64).reshape(1, 1, 1, 1, 8)
cartesian = KTrajectory(zero, ky, kx)
encoding = SpatialDimension(1, 10, 12)
sampling = CartesianSamplingOp(encoding, cartesian)
values['sampling_forward'] = pick(sampling(pattern((2, 2, 1, 10, 12), 0.5))[0])
values['sampling_adjoint'] = pick(sampling.adjoint(pattern((2, 2, 1, 6, 8), 1.5))[0])
values['sampling_mask'] = sampling.gram.mask
fourier = FourierOp(SpatialDimension(1, 8, 10), encoding, cartesian)
values['cartesian_forward'] = pick(fourier(pattern((2, 2, 1, 8, 10), 0.5))[0])
values['cartesian_adjoint'] = pick(fourier.adjoint(pattern((2, 2, 1, 6, 8), 1.5))[0])
values['cartesian_gram'] = pick(fourier.gram(pattern((2, 2, 1, 8, 10), 0.5))[0])

# points outside of the encoding matrix are ignored
outside = CartesianSamplingOp(encoding, KTrajectory(zero, ky, torch.arange(-8.0, 8, dtype=torch.float64).reshape(1, 1, 1, 1, 16)))
values['outside_forward'] = pick(outside(pattern((2, 2, 1, 10, 12), 0.5))[0])
values['outside_adjoint'] = pick(outside.adjoint(pattern((2, 2, 1, 6, 16), 1.5))[0])

# stack of stars: FFT with undersampling along z, NUFFT along y and x
ky, kx = radial(1, 6, 16, 1.0)
stack = KTrajectory(torch.tensor([-2.0, -1, 0, 2], dtype=torch.float64).reshape(1, 1, 4, 1, 1), ky, kx)
stars = FourierOp(SpatialDimension(4, 12, 12), SpatialDimension(6, 16, 16), stack)
values['stars_forward'] = pick(stars(pattern((1, 2, 4, 12, 12), 0.5))[0])
values['stars_adjoint'] = pick(stars.adjoint(pattern((1, 2, 4, 6, 16), 1.5))[0])
values['stars_gram'] = pick(stars.gram(pattern((1, 2, 4, 12, 12), 0.5))[0])

# off-resonance
shape = (2, 1, 6, 8)
img = pattern(shape, 0.5).to(torch.complex64)
b0_map = wave(48, 30, 0.7, 0).reshape(1, 6, 8).float()
readout_times = torch.linspace(0, 4e-3, 8)
fft = FastFourierOp(dim=(-2, -1))
for name, operator in (
    ('mfi', MultiFrequencyFourierOp(fft, b0_map, readout_times, n_bins=4)),
    ('tsr', TimeSegmentedFourierOp(fft, b0_map, readout_times, n_segments=4, n_design_frequencies=8)),
    ('cp', ConjugatePhaseFourierOp(fft, b0_map, readout_times)),
):
    values[f'{name}_forward'] = pick(operator(img)[0])
    values[f'{name}_adjoint'] = pick(operator.adjoint(img)[0])

dump('fourier', **values)
