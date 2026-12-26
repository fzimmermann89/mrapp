"""Reference values for the functionals and their proximal mappings."""

import torch
from dump import dump
from mr2.operators import functionals as F

torch.manual_seed(0)
ref: dict[str, torch.Tensor] = {}
shape = (2, 3, 2)
real, target_real = torch.randn(2, *shape)
cplx, target_cplx = torch.randn(2, *shape, dtype=torch.complex64)
weight = torch.rand(3, 1) + 0.5
sigma = torch.rand(2, 1, 1) + 0.2
ref.update(real=real, cplx=cplx, target_real=target_real, target_cplx=target_cplx, weight=weight, sigma=sigma)

# the same configurations are built in functionals.test.ts
configs = {
    'default': (real, {}, 0.7),
    'batched': (cplx, {'target': target_cplx, 'weight': weight, 'dim': (0, -1), 'divide_by_n': True, 'keepdim': True}, 0.7),
    'mean': (cplx, {'target': target_real, 'weight': 0.5 - 2j, 'divide_by_n': True}, 0.3),
    'tensor_sigma': (real, {'target': target_cplx, 'dim': -1}, sigma),
}
for cls in (F.L1Norm, F.L1NormViewAsReal, F.L2NormSquared, F.MSE, F.ZeroFunctional):
    for name, (x, kwargs, s) in configs.items():
        f = cls(**kwargs)
        key = f'{cls.__name__}_{name}'
        ref.update({f'{key}_value': f(x)[0], f'{key}_prox': f.prox(x, s)[0], f'{key}_pcc': f.prox_convex_conj(x, s)[0]})

group_weight = torch.rand(2, 3, 1) + 0.5
ref['group_weight'] = group_weight
l21_configs = {
    'default': (real, {}, 0.7),
    'batched': (cplx, {'target': target_cplx, 'weight': group_weight, 'dim': 0, 'divide_by_n': True, 'keepdim': True}, sigma),
    'groups': (cplx, {'target': 0.1, 'weight': -2.0, 'dim': (), 'group_dim': (0, 2)}, 0.3),
}
for name, (x, kwargs, s) in l21_configs.items():
    f = F.L21Norm(**{'group_dim': -1, **kwargs})
    key = f'L21Norm_{name}'
    ref.update({f'{key}_value': f(x)[0], f'{key}_prox': f.prox(x, s)[0], f'{key}_pcc': f.prox_convex_conj(x, s)[0]})

scaled = 2.5 * F.L1Norm(target=target_real)
ref.update(scaled_value=scaled(real)[0], scaled_prox=scaled.prox(real, 0.4)[0], scaled_pcc=scaled.prox_convex_conj(real, 0.4)[0])
separable = F.L1Norm() | (0.5 * F.L2NormSquared(target=target_cplx)) | F.ZeroFunctional()
ref['sum_value'] = separable(real, cplx, real)[0]
for i, (p, q) in enumerate(
    zip(separable.prox(real, cplx, real, sigma=0.4), separable.prox_convex_conj(real, cplx, real, sigma=0.4), strict=True)
):
    ref.update({f'sum_prox_{i}': p, f'sum_pcc_{i}': q})


def gradient(f, x):
    x = x.clone().requires_grad_()
    return torch.autograd.grad(f(x)[0].sum(), x)[0]


ref['L2NormSquared_grad'] = gradient(F.L2NormSquared(**configs['batched'][1]), cplx)
ref['L1Norm_grad'] = gradient(F.L1Norm(**configs['batched'][1]), cplx)
ref['L21Norm_grad'] = gradient(F.L21Norm(group_dim=-1, **l21_configs['batched'][1]), cplx)

# Rician likelihood, in double precision: small and large arguments of the Bessel function and a zero amplitude
amplitude = (torch.rand(shape) * 6).double()
amplitude[0, 0, 0] = 0
observed = (torch.rand(shape) * 6).double()
noise_std = torch.tensor([0.4, 1.0, 3.0]).double()[:, None]
rician_weight = torch.rand(2).double()
rician = F.RicianNegLogLikelihood(observed, noise_std, rician_weight, dim=(0, -1), divide_by_n=True, keepdim=True)
ref.update(amplitude=amplitude, observed=observed, noise_std=noise_std, rician_weight=rician_weight)
ref.update(rician_value=rician(amplitude)[0], rician_grad=gradient(rician, amplitude))
ref['rician_scalar'] = F.RicianNegLogLikelihood(2.0, 0.5)(amplitude)[0]

# SSIM and NCC of 2D images (z of size one), with and without mask
image = torch.rand(2, 1, 6, 7)
noisy = image + 0.2 * torch.randn(2, 1, 6, 7)
mask = torch.rand(1, 6, 7)
mask[:, :2] = 0
mask[:, 4, 5] = 0
image_cplx = torch.randn(2, 1, 6, 7, dtype=torch.complex64)
noisy_cplx = image_cplx + 0.2 * torch.randn(2, 1, 6, 7, dtype=torch.complex64)
ref.update(image=image, noisy=noisy, mask=mask, image_cplx=image_cplx, noisy_cplx=noisy_cplx)
for reduction in ('full', 'volume', 'none'):
    ref[f'ssim_{reduction}'] = F.SSIM(image, window_size=3, reduction=reduction)(noisy)[0]
    ref[f'ssim_mask_{reduction}'] = F.SSIM(image, mask, window_size=3, reduction=reduction)(noisy)[0]
    ref[f'ncc_{reduction}'] = F.NCC(image, reduction=reduction)(noisy)[0]
    ref[f'ncc_mask_{reduction}'] = F.NCC(image, mask, reduction=reduction)(noisy)[0]
    ref[f'ncc_window_{reduction}'] = F.NCC(image, window_size=3, reduction=reduction)(noisy)[0]
    ref[f'ncc_window_mask_{reduction}'] = F.NCC(image, mask, window_size=3, reduction=reduction)(noisy)[0]
ref['ssim_range'] = F.SSIM(image, data_range=torch.tensor(2.0), window_size=5, k1=0.02, k2=0.05)(noisy)[0]
ref['ssim_cplx'] = F.SSIM(image_cplx, mask, window_size=3)(noisy_cplx)[0]
ref['ncc_cplx'] = F.NCC(image_cplx, mask, window_size=3)(noisy_cplx)[0]
ref['ssim_grad'] = gradient(F.SSIM(image, mask, window_size=3), noisy)
ref['ncc_grad'] = gradient(F.NCC(image, mask, window_size=3), noisy)
ref['ncc_global_grad'] = gradient(F.NCC(image), noisy)

# nuclear norm of batches of rectangular matrices
matrices = torch.randn(2, 3, 5, dtype=torch.complex64)
matrix_target = torch.randn(3, 5, dtype=torch.complex64)
matrix_weight = torch.tensor([-2.0, 3j]).reshape(2, 1, 1)
matrix_sigma = torch.tensor([0.3, 1.7]).reshape(2, 1, 1)
ref.update(matrices=matrices, matrix_target=matrix_target, matrix_weight=matrix_weight, matrix_sigma=matrix_sigma)
nuclear_configs = {
    'default': (matrices.real, {}, 0.7),
    'batched': (matrices, {'target': matrix_target, 'weight': matrix_weight, 'divide_by_n': True, 'keepdim': True}, matrix_sigma),
    'each': (matrices, {'target': matrix_target, 'dim': ()}, 0.3),
}
for name, (x, kwargs, s) in nuclear_configs.items():
    f = F.NuclearNorm(**kwargs)
    key = f'NuclearNorm_{name}'
    ref.update({f'{key}_value': f(x)[0], f'{key}_prox': f.prox(x, s)[0], f'{key}_pcc': f.prox_convex_conj(x, s)[0]})
nuclear = F.NuclearNorm(**nuclear_configs['batched'][1])
ref['NuclearNorm_grad'] = gradient(nuclear, matrices)
ref['NuclearNorm_prox_grad'] = gradient(lambda x: (nuclear.prox(x, matrix_sigma)[0].abs().square(),), matrices)
ref['NuclearNorm_pcc_grad'] = gradient(lambda x: (nuclear.prox_convex_conj(x, matrix_sigma)[0].abs().square(),), matrices)

dump('functionals', **ref)
