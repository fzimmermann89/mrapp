"""Reference values for the closed-form signal models, dictionary matching and the lookup table."""

import torch
from dump import dump
from mr2.operators import DictionaryMatchOp, DifferentiableDictionaryMatchOp, LookupTableOp
from mr2.operators.models import (
    MOLLI,
    WASABI,
    WASABITI,
    InversionRecovery,
    MonoExponentialDecay,
    SaturationRecovery,
    SpoiledGRE,
    TransientSteadyStateWithPreparation,
)

torch.manual_seed(0)
values: dict[str, torch.Tensor] = {}


def real(*shape: int, low: float = 0.2, high: float = 2.0) -> torch.Tensor:
    """Uniform random real tensor."""
    return torch.rand(shape) * (high - low) + low


def cplx(*shape: int) -> torch.Tensor:
    """Random complex tensor."""
    return torch.polar(real(*shape), real(*shape, low=-3, high=3))


def loss(*outputs: torch.Tensor) -> torch.Tensor:
    """Scalar loss used for the gradients."""
    return sum(o.abs().square().sum() for o in outputs)


def gradients(function, inputs):  # noqa: ANN001, ANN201
    """Gradients of the loss of the outputs of `function` with respect to `inputs`."""
    leaves = [x.clone().requires_grad_(True) for x in inputs]
    return torch.autograd.grad(loss(*function(*leaves)), leaves)


# Signal models: constructor arguments, parameters, signal and gradients of sum(|signal|^2)
models = {
    'InversionRecovery': (InversionRecovery, (real(4, 2, 1),), (cplx(2, 3), real(2, 3))),
    'SaturationRecovery': (SaturationRecovery, (real(4),), (cplx(2, 1, 3), real(1, 2, 3))),
    'MonoExponentialDecay': (MonoExponentialDecay, (real(4, 2),), (cplx(2, 3), real(2, 3))),
    'MOLLI': (MOLLI, (torch.tensor(1.5),), (cplx(2, 3), real(2, 3), real(2, 3))),
    'SpoiledGRE': (
        SpoiledGRE,
        (real(2, low=0.1, high=1.0), torch.tensor(0.01), torch.tensor(0.05)),
        (cplx(2, 3), real(2, 3), real(2, 3, low=0.02, high=0.1)),
    ),
    'WASABI': (
        WASABI,
        (torch.linspace(-240, 240, 5),),
        (real(2, 3, low=-50, high=50), real(2, 3, low=0.5, high=1.5), cplx(2, 3), cplx(2, 3)),
    ),
    'WASABITI': (
        WASABITI,
        (torch.linspace(-240, 240, 5), real(5, low=1, high=3)),
        (real(2, 3, low=-50, high=50), real(2, 3, low=0.5, high=1.5), real(2, 3)),
    ),
    'TransientSteadyStateWithPreparation': (
        TransientSteadyStateWithPreparation,
        (real(4), real(2, 3, low=0.005, high=0.02), cplx(2, 3), real(2, 3, low=0.0, high=0.5)),
        (cplx(2, 3), real(2, 3), real(2, 3, low=0.05, high=0.5)),
    ),
}
for name, (cls, args, params) in models.items():
    model = cls(*args)
    values |= {f'{name}_arg{k}': a for k, a in enumerate(args)}
    values |= {f'{name}_param{k}': p for k, p in enumerate(params)}
    values[f'{name}_signal'] = model(*params)[0]
    values |= {f'{name}_grad{k}': g for k, g in enumerate(gradients(model, params))}

# Forward mode derivative of one model
model = InversionRecovery(values['InversionRecovery_arg0'])
params = models['InversionRecovery'][2]
tangents = (cplx(2, 3), real(2, 3))
values |= {f'jvp_tangent{k}': t for k, t in enumerate(tangents)}
values['jvp'] = torch.func.jvp(model, params, tangents)[1][0]

# Dictionary matching
ti = torch.tensor([0.1, 0.4, 0.9, 1.6, 3.0])
model = InversionRecovery(ti)
t1_dictionary = torch.linspace(0.2, 2.0, 40)
m0, t1 = cplx(2, 3), real(2, 3, low=0.3, high=1.9)
signal = model(m0, t1)[0] + 0.01 * torch.randn(5, 2, 3, dtype=torch.complex64)
values |= {'match_ti': ti, 'match_t1_dictionary': t1_dictionary, 'match_signal': signal}

for scaling, key in ((0, 'scaled'), (None, 'unscaled')):
    op = DictionaryMatchOp(model, index_of_scaling_parameter=scaling, batch_size=4)
    op.append(torch.ones(1), t1_dictionary[:25]).append(torch.ones(1), t1_dictionary[25:])
    values |= {f'match_{key}{k}': x for k, x in enumerate(op(signal))}

# Differentiable dictionary matching: results, signal approximation and gradients with respect to the signal
prior = (torch.full((2, 3), 1 + 0.5j), real(3, low=0.5, high=1.5))
precision = (real(2, 3, low=0.1, high=1.0), torch.tensor(5.0))
values |= {'prior0': prior[0], 'prior1': prior[1], 'precision0': precision[0], 'precision1': precision[1]}
for scaling, key in ((0, 'scaled'), (None, 'unscaled')):
    op = DifferentiableDictionaryMatchOp(model, index_of_scaling_parameter=scaling, batch_size=4)
    op.append(torch.ones(1), t1_dictionary[:25]).append(torch.ones(1), t1_dictionary[25:])
    if scaling is None:
        signal_k, prior_k = signal.real / m0.real, (torch.ones(2, 3), prior[1])
    else:
        signal_k, prior_k = signal, prior
    values[f'diff_{key}_signal'] = signal_k
    values |= {f'diff_{key}_partial{k}': p for k, p in enumerate(op.partials)}
    for name, kwargs in (('plain', {}), ('prior', {'prior': prior_k, 'prior_precision': precision})):
        result, approximation = op(signal_k, return_signal=True, **kwargs)
        values |= {f'diff_{key}_{name}{k}': x for k, x in enumerate(result)}
        values[f'diff_{key}_{name}_approximation'] = approximation
        (values[f'diff_{key}_{name}_grad'],) = gradients(lambda s, kwargs=kwargs, op=op: op(s, **kwargs), (signal_k,))
values['diff_single_precision'] = op(signal_k, prior=prior_k, prior_precision=precision[1])[1]

# Lookup tables with one, two and three interpolated parameters; queries partly outside of the grid
molli = MOLLI(torch.tensor([0.2, 1.0, 2.5]))
lookups = {
    'lookup1': (LookupTableOp(model, ((0.2, 2.0, 30),), 0), (cplx(2, 3), real(2, 3, low=0.1, high=2.1))),
    'lookup2': (
        LookupTableOp(molli, ((0.5, 2.0, 2), (0.3, 2.0, 21)), 0),
        (cplx(2, 1), real(2, 3, low=0.4, high=2.1), real(1, 3, low=0.2, high=2.1)),
    ),
    'lookup3': (
        LookupTableOp(molli, ((0.5, 2.0, 4), (0.5, 2.0, 5), (0.3, 2.0, 6))),
        (real(2, 3, low=0.4, high=2.1), real(2, 3, low=0.4, high=2.1), real(2, 3, low=0.2, high=2.1)),
    ),
}
for name, (op, params) in lookups.items():
    values |= {f'{name}_param{k}': p for k, p in enumerate(params)}
    values[f'{name}_result'] = op(*params)[0]
    values |= {f'{name}_grad{k}': g for k, g in enumerate(gradients(op, params))}

dump('models', **{key: value.contiguous() for key, value in values.items()})
