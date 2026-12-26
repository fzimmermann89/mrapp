"""Reference values for the basic operators and the conjugate gradient."""

import torch
from dump import dump
from mr2.algorithms.optimizers import cg
from mr2.data import KTrajectory, SpatialDimension
from mr2.operators import FastFourierOp, SensitivityOp
from mr2.operators.GaussianSplatOp import GaussianSplatKSpaceOp, GaussianSplatOp

torch.manual_seed(0)
img = torch.randn(2, 1, 2, 6, 8, dtype=torch.complex64)
csm = torch.randn(2, 3, 2, 6, 8, dtype=torch.complex64)
fft = FastFourierOp(dim=(-2, -1), recon_matrix=(6, 8), encoding_matrix=(8, 9))
acquisition = fft @ SensitivityOp(csm)
(kspace,) = acquisition(img)
(adjoint,) = acquisition.H(kspace)
normal = acquisition.gram + 0.1
(solution,) = cg(normal, adjoint, max_iterations=5, tolerance=0)
# Gaussian blobs in 2D with a batch dimension and in 3D
coefficients = torch.randn(2, 3, 5, dtype=torch.complex64)
centers = 3 * torch.randn(2, 2, 5)
sigma = 0.5 + torch.rand(2, 2, 5)
matrix = SpatialDimension(1, 6, 8)
traj = KTrajectory(torch.zeros(1, 1, 1, 1, 1), 0.5 * torch.arange(-3, 3).reshape(1, 1, 1, -1, 1), torch.arange(-4, 4).reshape(1, 1, 1, 1, -1))
(splat,) = GaussianSplatOp(matrix)(coefficients, centers, sigma)
(splat_k,) = GaussianSplatKSpaceOp(matrix, traj)(coefficients, centers, sigma)
centers3, sigma3 = 2 * torch.randn(3, 5), 0.5 + torch.rand(3, 5)
matrix3 = SpatialDimension(4, 6, 8)
traj3 = KTrajectory(torch.arange(-2, 2).reshape(1, 1, -1, 1, 1) + 0.25, traj.ky, traj.kx)
(splat3,) = GaussianSplatOp(matrix3)(coefficients[0, :2], centers3, sigma3)
(splat3_k,) = GaussianSplatKSpaceOp(matrix3, traj3)(coefficients[0, :2], centers3, sigma3)
dump(
    'operators', img=img, csm=csm, kspace=kspace, adjoint=adjoint, solution=solution,
    coefficients=coefficients, centers=centers, sigma=sigma, splat=splat, splat_k=splat_k,
    centers3=centers3, sigma3=sigma3, splat3=splat3, splat3_k=splat3_k,
    kz3=traj3.kz, ky=traj.ky, kx=traj.kx,
)  # fmt: skip
