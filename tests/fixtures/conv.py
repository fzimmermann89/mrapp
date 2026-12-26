"""Reference values for convolution, ConvolutionOp, WaveletOp, filters and PCACompressionOp."""

import warnings

import torch
from dump import dump
from mr2.operators import PCACompressionOp, WaveletOp
from mr2.utils import filters
from torch.nn import functional

torch.manual_seed(0)
values = {}


def randn(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.randn(*shape, dtype=dtype)


# conv and convTranspose: (name, input, kernel, stride, padding, dilation), batch and channels first
cases = [
    ('conv1', randn(1, 2, 7), randn(3, 2, 3), (2,), (1,), (1,)),
    ('conv2', randn(1, 2, 4, 5, dtype=torch.complex64), randn(2, 2, 3, 2, dtype=torch.complex64), (2, 1), (1, 0), (1, 2)),
    ('conv3', randn(1, 1, 3, 3, 2), randn(2, 1, 3, 2, 2, dtype=torch.complex64), (1, 1, 1), (1, 1, 0), (1, 1, 1)),
]
for name, x, kernel, stride, padding, dilation in cases:
    n = kernel.ndim - 2
    conv = (functional.conv1d, functional.conv2d, functional.conv3d)[n - 1]
    dtype = torch.promote_types(x.dtype, kernel.dtype)
    x_grad, kernel_grad = x.to(dtype).requires_grad_(), kernel.to(dtype).requires_grad_()
    y = conv(x_grad, kernel_grad, stride=stride, padding=padding, dilation=dilation)
    # the transpose without conjugation is the adjoint for the conjugated kernel
    conjugated = conv(x_grad, kernel_grad.conj(), stride=stride, padding=padding, dilation=dilation)
    (transposed,) = torch.autograd.grad(conjugated, x_grad, y.detach())
    grad_x, grad_kernel = torch.autograd.grad(y.abs().square().sum(), (x_grad, kernel_grad))
    values |= {
        f'{name}_x': x,
        f'{name}_kernel': kernel,
        f'{name}_y': y,
        f'{name}_transposed': transposed,
        f'{name}_grad_x': grad_x,
        f'{name}_grad_kernel': grad_kernel,
    }

# ConvolutionOp as defined in its docstring: channels first, then batch, padding by half the kernel size
x = randn(2, 1, 3, 4, dtype=torch.complex64)
kernel = randn(2, 2, 3, 3, dtype=torch.complex64)
v = randn(2, 1, 3, 4, dtype=torch.complex64)
values |= {'op_x': x, 'op_kernel': kernel, 'op_v': v}
for mode, correlation in (('constant', True), ('circular', False), ('reflect', True), ('replicate', False)):
    weight = kernel if correlation else kernel.flip((-2, -1))
    x_grad = x.movedim(0, 1).clone().requires_grad_()
    y = functional.conv2d(functional.pad(x_grad, (1, 1, 1, 1), mode=mode), weight)
    (adjoint,) = torch.autograd.grad(y, x_grad, v.movedim(0, 1))
    values |= {f'op_{mode}': y.movedim(1, 0), f'op_{mode}_adjoint': adjoint.movedim(1, 0)}

# WaveletOp: (name, shape, dtype, dims, wavelet, level, domain shape or None)
wavelets = [
    ('wave1', (2, 8), torch.complex64, (-1,), 'haar', None, (8,)),
    ('wave2', (6, 10), torch.float32, (-2, -1), 'db2', 2, (6, 10)),
    ('wave3', (4, 4, 4), torch.float32, (-3, -2, -1), 'db2', 1, (4, 4, 4)),
    ('wave4', (4, 2, 6), torch.float32, (0, 2), 'sym2', 1, (4, 6)),
    ('wave5', (7, 5), torch.float32, (-2, -1), 'coif1', 1, None),
    ('wave6', (10,), torch.float32, (-1,), 'bior2.2', 1, (10,)),
    ('wave7', (4, 2), torch.complex64, (-2, -1), 'rbio1.3', 0, (4, 2)),
    ('wave8', (16,), torch.float32, (-1,), 'db4', 2, (16,)),
]
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    for name, shape, dtype, dims, wavelet, level, domain_shape in wavelets:
        op = WaveletOp(domain_shape, dims, wavelet, level)
        x = randn(*shape, dtype=dtype)
        (coefficients,) = op(x)
        values |= {f'{name}_x': x, f'{name}_y': coefficients}
        if domain_shape is not None and (level == 0 or not wavelet.startswith('bior')):
            values[f'{name}_adjoint'] = op.H(coefficients)[0]

# filters
x = randn(2, 4, 5)
complex_kernel = randn(3, dtype=torch.complex64)
coordinate = torch.linspace(-2, 2, 5)
values |= {
    'filter_x': x,
    'filter_kernel': complex_kernel,
    'filter_none': filters.filter_separable(x, (torch.tensor([1.0, 2.0, 3.0, 4.0]), complex_kernel), (-1, -2), 'none'),
    'filter_circular': filters.filter_separable(x, (torch.tensor([1.0, 2.0, 3.0, 4.0]),), (1,), 'circular'),
    'gaussian': filters.gaussian_filter(x, (1.0, 0.5), (-1, -2), pad_mode='reflect'),
    'gaussian_all': filters.gaussian_filter(x, 0.7),
    'uniform': filters.uniform_filter(x, (3, 4), (0, 2)),
    'uniform_value': filters.uniform_filter(x, 3, -1, pad_value=1.5),
    'uniform_replicate': filters.uniform_filter(x, 11, -1, pad_mode='replicate'),
    'gabor': filters.gabor_filters_2d(3, (5, 4), sigma=1.5, frequency=0.2),
    'dct': filters.dct_filters((2, 3)),
    'fft': filters.fft_filters((2, 3)),
    'coordinate': coordinate,
    'hann': filters.hann_window(coordinate, 3.0),
    'gaussian_window': filters.gaussian_window(coordinate, 1.5),
    'radial_hann': filters.radial_hann_window((coordinate[:, None], coordinate[None, :]), (3.0, 2.0)),
}

# PCACompressionOp: the principal subspace is unique, its basis only up to a phase
data = randn(2, 6, 4, dtype=torch.complex64) * torch.linspace(1, 3, 4)
x = randn(2, 2, 4, dtype=torch.complex64)
values |= {'pca_data': data, 'pca_x': x}
for centering in (True, False):
    op = PCACompressionOp(data, 3, centering=centering)
    values |= {f'pca_{centering}': op.H(op(x)[0])[0], f'pca_{centering}_abs': op(x)[0].abs()}

dump('conv', **{key: value.contiguous() for key, value in values.items()})
