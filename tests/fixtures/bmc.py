"""Reference values for the Bloch-McConnell simulation."""

import torch
from dump import dump
from mr2.data.SpatialDimension import SpatialDimension
from mr2.operators.models.BMC import (
    AcquisitionBlock,
    BMCSequence,
    ConstantRFBlock,
    DelayBlock,
    GradientBlock,
    LongitudinalReadoutBlock,
    LorentzianMT,
    Parameters,
    PiecewiseRFBlock,
    ResetBlock,
    SliceSelectiveRFBlock,
    SpoilBlock,
    SuperLorentzianMT,
    gradient_to_extra_off_resonance,
    initial_state,
    system_matrix,
)
from mr2.utils.slice_profiles import SliceGaussian
from mr2.utils.unit_conversion import GYROMAGNETIC_RATIO_PROTON

values: dict[str, torch.Tensor] = {}
larmor = GYROMAGNETIC_RATIO_PROTON * 3.0 / 1e6


def reference(name: str, model, *parameters: torch.Tensor) -> None:
    """Store the signals and the gradients of the sum of their squared magnitudes."""
    parameters = tuple(p.clone().requires_grad_() for p in parameters)
    signals = model(*parameters)
    gradients = torch.autograd.grad(sum(s.abs().square().sum() for s in signals), parameters)
    values.update({f'{name}_signal{i}': s for i, s in enumerate(signals)})
    values.update({f'{name}_grad{i}': g for i, g in enumerate(gradients)})
    values.update({f'{name}_parameter{i}': p for i, p in enumerate(parameters)})


# CEST with two pools: saturation, spoiling and readout for several offsets
offsets = torch.tensor([-300.0, -4.0, -2.1, -1.9, -1.0, 0.0, 1.0, 1.9, 3.0])
values['offsets'] = offsets
cest = BMCSequence([ConstantRFBlock(2.0, 2e-6 * GYROMAGNETIC_RATIO_PROTON), SpoilBlock(6.5e-3), LongitudinalReadoutBlock(0)])
values['cest_duration'] = cest.duration
reference(
    'cest',
    lambda m0, t1, t2, k, shift: cest(Parameters(m0, t1, t2, k, shift, static_off_resonance=-2 * torch.pi * offsets * larmor))[1],
    torch.tensor([1.0, 0.02]),
    torch.tensor([3.0, 1.05]),
    torch.tensor([2.0, 0.1]),
    torch.tensor([[0.0, 50.0], [0.02 * 50.0, 0.0]]),
    torch.tensor([0.0, 1.9 * larmor]),
)

# train of shaped pulses at the offsets with five pools
envelope = 120 * torch.exp(-0.5 * torch.linspace(-2, 2, 12) ** 2)
train_offsets = torch.tensor([-8.0, -3.5, -3.0, 0.0, 2.0, 3.5]) * larmor
values.update(envelope=envelope, train_offsets=train_offsets)
train = BMCSequence([ResetBlock()])
for i in range(3):
    phase = (2 * torch.pi * train_offsets * 12e-3 * i) % (2 * torch.pi)
    values[f'train_phase{i}'] = phase
    train.append(PiecewiseRFBlock(envelope, rf_phase=phase[None, :], rf_frequency=train_offsets[None, :], dt=1e-3))
    train.append(DelayBlock(5e-3))
train.append(SpoilBlock(6.5e-3))
train.append(LongitudinalReadoutBlock(0))
train.append(AcquisitionBlock())
values['train_duration'] = train.duration
fractions = torch.tensor([1.0, 0.0009009, 0.0009009, 0.0045, 0.1351])
exchange = torch.zeros(5, 5)
exchange[0, 1:] = torch.tensor([50.0, 1000.0, 20.0, 30.0])
exchange[1:, 0] = exchange[0, 1:] * fractions[1:]
reference(
    'train',
    lambda m0, t1, t2, k, shift: train(Parameters(m0, t1, t2, k, shift))[1],
    fractions,
    torch.tensor([1.0, 1.0, 1.0, 1.3, 1.0]),
    torch.tensor([0.040, 0.1, 0.1, 0.005, 4.0e-5]),
    exchange,
    torch.tensor([0.0, 3.5, 2.0, -3.0, -3.0]) * larmor,
)

# magnetization transfer pool with a lineshape, complex relative B1 and all readouts
mt_sequence = BMCSequence(
    [
        ConstantRFBlock(0.3, 40.0, rf_phase=0.3, rf_frequency=torch.tensor([500.0, 2000.0, -1000.0])),
        AcquisitionBlock(),
        DelayBlock(0.01),
        LongitudinalReadoutBlock(0),
        AcquisitionBlock(0),
    ]
)
for name, mt in (('lorentzian', LorentzianMT(1, torch.tensor(1e-5))), ('super_lorentzian', SuperLorentzianMT(1, torch.tensor(1e-5), 31))):
    reference(
        name,
        lambda m0, t1, t2, k, b1, mt=mt: mt_sequence(Parameters(m0, t1, t2, k, relative_b1=b1, mt_saturation=mt))[1],
        torch.tensor([1.0, 0.15]),
        torch.tensor([1.2, 1.0]),
        torch.tensor([0.06, 1e-5]),
        torch.tensor([[0.0, 30.0], [0.15 * 30.0, 0.0]]),
        torch.polar(torch.tensor([0.8, 1.0, 1.1]), torch.tensor([0.0, 0.2, -0.3])),
    )
values['lorentzian_lineshape'] = LorentzianMT(1, torch.tensor(1e-5))(torch.tensor([0.0, 1e3, -2e4]))
values['super_lorentzian_lineshape'] = SuperLorentzianMT(1, torch.tensor(1e-5), 31)(torch.tensor([0.0, 1e3, -2e4]))

# isochromats: slice selective excitation with B1 per isochromat, gradient and readout
positions = SpatialDimension(z=torch.linspace(-3e-3, 3e-3, 7), y=torch.linspace(-1e-3, 1e-3, 7), x=torch.tensor([5e-4]))
excitation = BMCSequence([SliceSelectiveRFBlock(envelope, SliceGaussian(4e-3), positions, rf_phase=0.2, dt=1e-4), AcquisitionBlock(0)])
readout = BMCSequence(
    [GradientBlock(2e-3, positions, gradient_z=0.004, gradient_y=-0.002, gradient_x=0.001), AcquisitionBlock(0), AcquisitionBlock()]
)
single = Parameters(torch.tensor([1.0]), torch.tensor([1.2]), torch.tensor([0.08]), torch.tensor([[0.0]]), torch.tensor([20.0]))
b1 = torch.polar(0.9 + 0.03 * torch.arange(7), 0.1 * torch.arange(7))
with_b1 = Parameters(single.equilibrium_magnetization, single.t1, single.t2, single.exchange_rate, relative_b1=b1)
excited, (excited_signal,) = excitation(with_b1, initial_state(single).expand(7, -1, -1))
dephased, (dephased_signal, dephased_pools) = readout(single, excited)
values.update(b1=b1, excited=excited, excited_signal=excited_signal, dephased=dephased)
values.update(dephased_signal=dephased_signal, dephased_pools=dephased_pools, readout_duration=readout.duration)
extra = gradient_to_extra_off_resonance(torch.tensor([0.004, 0.01]), None, 0.001, positions)
explicit = PiecewiseRFBlock(envelope[:, None, None], dt=torch.full((12, 1, 1), 1e-4), extra_off_resonance=extra[None])
values.update(extra=extra, explicit_state=explicit(single, initial_state(single).expand(2, 7, -1, -1).unsqueeze(-3))[0])
matrix, c = system_matrix(single, 30.0, 0.4, 100.0, extra)
values.update(system_matrix=matrix, system_c=c)

dump('bmc', **values)
