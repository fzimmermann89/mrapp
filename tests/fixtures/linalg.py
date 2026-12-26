"""Reference values for the linear algebra of small matrices, computed with torch in double precision."""

import torch
from dump import dump

torch.manual_seed(0)
c64 = torch.complex64
out: dict[str, torch.Tensor] = {}


def double(x: torch.Tensor) -> torch.Tensor:
    """Convert to double precision."""
    return x.to(torch.complex128 if x.is_complex() else torch.float64)


def hermitian(x: torch.Tensor) -> torch.Tensor:
    """Hermitian part times two."""
    return x + x.mH


# eigh: real and complex batches, repeated eigenvalues, a larger matrix
q = torch.linalg.qr(torch.randn(6, 6, dtype=c64)).Q
eigh_inputs = {
    'real': hermitian(torch.randn(3, 5, 5)),
    'complex': hermitian(torch.randn(2, 6, 6, dtype=c64)),
    'repeated': (q * torch.tensor([1.0, 1, 1, 2, 2, 3])) @ q.mH,
    'large': hermitian(torch.randn(16, 16)),
}
for name, h in eigh_inputs.items():
    out[f'eigh_{name}'] = h
    out[f'eigh_{name}_values'] = torch.linalg.eigvalsh(double(h))

# svd: tall, wide, through the Gram matrix, rank deficient, larger
deficient = torch.randn(2, 6, 2, dtype=c64) @ torch.randn(2, 2, 5, dtype=c64)
duplicated = torch.randn(5, 3)[:, [0, 1, 1, 2, 0]]
svd_inputs = {
    'tall': torch.randn(2, 7, 4),
    'wide': torch.randn(2, 4, 6, dtype=c64),
    'gram': torch.randn(2, 14, 3, dtype=c64),
    'deficient': deficient,
    'duplicated': duplicated,
    'gram_deficient': torch.randn(20, 2) @ torch.randn(2, 4),
    'large': torch.randn(8, 12, dtype=c64),
}
for name, a in svd_inputs.items():
    s = torch.linalg.svdvals(double(a))
    out[f'svd_{name}'] = a
    out[f'svd_{name}_values'] = s
    if name in ('wide', 'deficient', 'gram_deficient'):
        out[f'svd_{name}_pinv'] = torch.linalg.pinv(double(a), rtol=1e-5)
    out[f'svd_{name}_rank'] = torch.linalg.matrix_rank(double(a), rtol=1e-5)
    out[f'svd_{name}_norms'] = torch.stack([torch.linalg.matrix_norm(double(a), ord=o) for o in ('fro', 2, 'nuc')])

# direct solvers
a = torch.randn(2, 5, 5, dtype=c64)
b = torch.randn(2, 5, 2, dtype=c64)
a_real = torch.randn(3, 4, 4)
positive = a @ a.mH + torch.eye(5)
lower = torch.linalg.cholesky(double(positive))
tall = svd_inputs['tall']
tall_rhs = torch.randn(2, 7, 2)
wide_rhs = torch.randn(2, 4, 3, dtype=c64)
out |= {
    'a': a,
    'b': b,
    'a_real': a_real,
    'solve': torch.linalg.solve(double(a), double(b)),
    'inv': torch.linalg.inv(double(a)),
    'det': torch.linalg.det(double(a)),
    'det_real': torch.linalg.det(double(a_real)),
    'positive': positive,
    'cholesky': lower,
    'triangular_lower': torch.linalg.solve_triangular(lower, double(b), upper=False),
    'triangular_upper': torch.linalg.solve_triangular(lower.mH, double(b), upper=True),
    'tall_rhs': tall_rhs,
    'lstsq_tall': torch.linalg.lstsq(double(tall), double(tall_rhs)).solution,
    'wide_rhs': wide_rhs,
    'lstsq_wide': torch.linalg.lstsq(double(svd_inputs['wide']), double(wide_rhs), driver='gelsd').solution,
}
for name in ('tall', 'wide', 'duplicated'):
    out[f'qr_{name}_q'], out[f'qr_{name}_r'] = torch.linalg.qr(double(svd_inputs[name]))

# matrix exponential of small and large norm, products
e = torch.randn(2, 4, 4, dtype=c64)
e_large = 6 * torch.randn(3, 3)
e_large = e_large - e_large.T - 2 * torch.eye(3)
u, v = torch.randn(2, 4, 3), torch.randn(4, 3)
k1, k2 = torch.randn(2, 3, dtype=c64), torch.randn(2, 2)
out |= {
    'e': e,
    'exp': torch.matrix_exp(double(e)),
    'e_large': e_large,
    'exp_large': torch.matrix_exp(double(e_large)),
    'u': u,
    'v': v,
    'cross': torch.linalg.cross(u, v.expand(2, 4, 3)),
    'k1': k1,
    'k2': k2,
    'kron': torch.kron(k1, k2),
}


def gradient(f, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Gradients of the real scalar function `f` in double precision."""
    leaves = [double(x).requires_grad_() for x in inputs]
    return torch.autograd.grad(f(*leaves), leaves)


h = eigh_inputs['complex'][0]
weights = torch.linspace(1, 2, 6)
mask = torch.linspace(-1, 1, 36).reshape(6, 6)


def eigh_loss(x: torch.Tensor) -> torch.Tensor:
    """Loss that does not depend on the phase of the eigenvectors."""
    values, vectors = torch.linalg.eigh(x)
    return (values * weights.double()).sum() + (vectors.abs().square() * mask.double()).sum()


out['grad_solve_a'], out['grad_solve_b'] = gradient(lambda x, y: torch.linalg.solve(x, y).abs().square().sum(), a, b)
(out['grad_inv'],) = gradient(lambda x: torch.linalg.inv(x).abs().square().sum(), a)
(out['grad_det'],) = gradient(lambda x: torch.linalg.det(x).abs().square().sum(), a)
(out['grad_exp'],) = gradient(lambda x: torch.matrix_exp(x).abs().square().sum(), e)
(out['grad_eigh'],) = gradient(eigh_loss, h)
out['grad_triangular_a'], out['grad_triangular_b'] = gradient(
    lambda x, y: torch.linalg.solve_triangular(x, y, upper=False).abs().square().sum(), lower, b
)
out['weights'], out['mask'] = weights, mask



def congruential(shape: tuple[int, ...]) -> torch.Tensor:
    """Complex values in [-0.5, 0.5) from a linear congruential generator that the test repeats."""
    global state
    values = []
    for _ in range(2 * int(torch.tensor(shape).prod())):
        state = (state * 1664525 + 1013904223) % 2**32
        values.append(state / 2**32 - 0.5)
    return torch.view_as_complex(torch.tensor(values, dtype=torch.float32).reshape(*shape, 2))


# eigh of a larger Gram matrix of low rank plus noise, as in ESPIRiT. Only the eigenvalues are stored.
state = 1
calibration = congruential((300, 16)) @ congruential((16, 300)) + 0.01 * congruential((300, 300))
out['eigh_gram_values'] = torch.linalg.eigvalsh(double(calibration.mH @ calibration))

dump('linalg', **out)
