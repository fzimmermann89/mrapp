"""Reference values for the utilities and the varimax rotation."""

import torch
from dump import dump
from mr2.algorithms.varimax import varimax
from mr2.utils.ema import EMADict
from mr2.utils.split_idx import split_idx
from mr2.utils.summarize import summarize_values
from mr2.utils.vector_norm import vector_norm


def codes(text: str) -> torch.Tensor:
    """Code points of a string."""
    return torch.tensor([ord(character) for character in text])


torch.manual_seed(0)
idx = torch.randperm(20)

x = torch.randn(3, 4, dtype=torch.complex64)
x[1] = 0
x_real = x.real.clone().requires_grad_()
(norm_grad,) = torch.autograd.grad(vector_norm(x_real, dim=-1).sum(), x_real)

ema = EMADict(0.9)
for value in (x, 2 * x.roll(1, 0), -x):
    ema.update({'x': value, 'count': torch.tensor(int(value.real.sum()))})

phi = torch.randn(2, 3, 6, dtype=torch.complex64)
values = torch.arange(8.0).reshape(2, 4)
summaries = {
    'summary_range': summarize_values(values),
    'summary_short': summarize_values(torch.tensor([1.5, -2.25, 1000.0])),
    'summary_scientific': summarize_values(values * 1e-5 + 1e-7),
    'summary_int': summarize_values(torch.arange(-3, 9, dtype=torch.int32), 3),
    'summary_constant': summarize_values(torch.full((2, 2), 0.25)),
    'summary_scalar': summarize_values(torch.tensor(12345.0)),
    'summary_complex': summarize_values(torch.arange(8.0) * (0.5 - 1.25j)),
    'summary_complex_short': summarize_values(torch.arange(5.0) * (0.5 - 1.25j) + 2j),
    'summary_complex_constant': summarize_values(torch.full((3,), 1 - 2.5j)),
}
print(summaries)

dump(
    'utils',
    idx=idx,
    split=split_idx(idx, 5),
    split_overlap=split_idx(idx, 6, 2),
    split_cyclic=split_idx(idx, 6, 2, cyclic=True),
    x=x,
    norm=vector_norm(x, dim=-1),
    norm_all=vector_norm(x),
    norm_grad=norm_grad,
    ema=ema['x'],
    ema_count=ema['count'],
    phi=phi,
    varimax=varimax(phi),
    orthomax=varimax(phi, gamma=0.5, n_iterations=3),
    **{key: codes(text) for key, text in summaries.items()},
)
