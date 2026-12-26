"""Reference values for pgd, pdhg, admm, the differentiable solvers and the denoising algorithms."""

import torch
from dump import dump
from mr2.algorithms.denoising import analysis_denoising, synthesis_denoising, total_variation_denoising, wavelet_denoising
from mr2.algorithms.optimizers import admm_l2, admm_linear, pdhg, pgd
from mr2.operators import (
    ConjugateGradientOp,
    FastFourierOp,
    FiniteDifferenceOp,
    IdentityOp,
    OptimizerOp,
    SensitivityOp,
)
from mr2.operators.functionals import L1Norm, L2NormSquared

torch.manual_seed(0)
ref: dict[str, torch.Tensor] = {}
fft = FastFourierOp(dim=(-2, -1))
nabla = FiniteDifferenceOp(dim=(-2, -1), mode='forward')

# pgd
kspace = torch.randn(6, 6, dtype=torch.complex64)
ones = torch.ones(6, 6, dtype=torch.complex64)
f = L2NormSquared(target=kspace) @ fft
ref['kspace'] = kspace
(ref['pgd_fixed'],) = pgd(f, 0.1 * L1Norm(), ones, stepsize=0.4, max_iterations=5)
stepsizes = []
(ref['pgd_backtrack'],) = pgd(
    f,
    0.1 * L1Norm(),
    ones,
    stepsize=1.5,
    max_iterations=5,
    backtrack_factor=0.5,
    convergent_iterates_variant=True,
    callback=lambda status: stepsizes.append(status['stepsize']),
)
ref['pgd_stepsize'] = torch.tensor(stepsizes[-1])
a, b = torch.randn(2, 5)
ref.update(a=a, b=b)


class Coupled(torch.nn.Module):
    """Smooth function of two variables."""

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor]:
        """Evaluate."""
        return ((x - a).square().sum() + (x * y - b).square().sum(),)


ref['pgd_two_x'], ref['pgd_two_y'] = pgd(
    Coupled(), 0.1 * L1Norm() | 0.5 * L2NormSquared(), (a, b), stepsize=0.05, max_iterations=5
)

# pdhg
image = torch.randn(6, 6)
ref['image'] = image
tv = (L2NormSquared(target=image) | 0.2 * L1Norm(), None, IdentityOp() % nabla, (torch.zeros(6, 6),))
steps = {'primal_stepsize': 0.3, 'dual_stepsize': 0.3, 'relaxation': 0.9}
(ref['pdhg'],) = pdhg(*tv, max_iterations=6, **steps)
(ref['pdhg_converged'],) = pdhg(*tv, max_iterations=2000, tolerance=1e-7)
(ref['pdhg_single'],) = pdhg(
    0.3 * L1Norm(), 0.5 * L2NormSquared(target=image), fft, (image + 0j,), max_iterations=6, primal_stepsize=0.5
)

# admm
(ref['admm_linear'],) = admm_linear(
    0.5 * L2NormSquared(target=image), 0.2 * L1Norm(), nabla, torch.zeros(6, 6), tau=1.0, mu=0.1, max_iterations=8
)
l2_args = (0.1 * L1Norm(), fft, kspace, nabla, ones)
(ref['admm_l2'],) = admm_l2(*l2_args, tau=0.5, max_iterations=4)
(ref['admm_l2_residual'],) = admm_l2(*l2_args, tau=0.5, max_iterations=200, tolerance=1e-2, stopping_criterion='residual')

# ConjugateGradientOp
csm = torch.randn(3, 1, 4, 4, dtype=torch.complex64)
sensitivity = SensitivityOp(csm)
alpha = torch.tensor(0.5)
x0 = torch.randn(1, 4, 4, dtype=torch.complex64)
y = torch.randn(3, 1, 4, 4, dtype=torch.complex64)
torch.rand(1, 4, 4)  # keeps the random values that follow
cg_op = ConjugateGradientOp(
    lambda alpha, x0, y: sensitivity.gram + alpha,
    lambda alpha, x0, y: (sensitivity.H(y)[0] + alpha * x0,),
    tolerance=1e-7,
    max_iterations=30,
)
(solution,) = cg_op(alpha, x0, y)
ref.update(csm=csm, cg_x0=x0, cg_y=y, cg_solution=solution)

# OptimizerOp
target = torch.randn(5, requires_grad=True)
x_reg = torch.randn(5, requires_grad=True)
weight = torch.tensor(0.7, requires_grad=True)
w5 = torch.rand(5)
optimizer_op = OptimizerOp(
    lambda target, weight, x_reg: lambda x: (
        (x + 0.3 * x**3 - target).square().sum() + weight * (x - x_reg).square().sum(),
    ),
    lambda _target, _weight, x_reg: (x_reg,),
)
(minimizer,) = optimizer_op(target, weight, x_reg)
grads = torch.autograd.grad((minimizer * w5).sum(), (target, weight, x_reg))
ref.update(opt_target=target, opt_x_reg=x_reg, opt_w=w5, opt_solution=minimizer)
ref.update(opt_grad_target=grads[0], opt_grad_weight=grads[1], opt_grad_x_reg=grads[2])

# denoising
noisy = torch.randn(8, 8, dtype=torch.complex64)
ref['noisy'] = noisy
ref['tv'] = total_variation_denoising(noisy, (-2, -1), (0.2, 0.4), max_iterations=400)
ref['analysis'] = analysis_denoising(noisy, nabla, 0.3, max_iterations=400)
ref['synthesis'] = synthesis_denoising(noisy, fft, 0.5, max_iterations=50)
ref['synthesis_low_pass'] = synthesis_denoising(noisy, fft, 0.5, tolerance=1e-6, low_pass_operator=0.5 * nabla)
ref['wavelet'] = wavelet_denoising(noisy, (-2, -1), 0.3, wavelet_name='db2')
ref['wavelet_level'] = wavelet_denoising(noisy.real, (-1,), 0.3, wavelet_name='haar', level=2)

dump('proximalOptimizers', **ref)
