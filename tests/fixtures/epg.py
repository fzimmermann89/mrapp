"""Reference values for the EPG blocks and the signal models built on them."""

import torch
from dump import dump
from mr2.operators.models import CardiacFingerprinting, MultiEchoSpinEcho, NeuroMRF
from mr2.operators.models.EPG import (
    AcquisitionBlock,
    DelayBlock,
    EPGSequence,
    FispBlock,
    GradientDephasingBlock,
    InversionBlock,
    Parameters,
    RFBlock,
    T1RhoPrepBlock,
    T2PrepBlock,
    TseBlock,
)

torch.manual_seed(0)
values: dict[str, torch.Tensor] = {}


def reference(name: str, model, *parameters: torch.Tensor, every: int = 1) -> None:
    """Store the signal and the gradients of the summed squared magnitude of the signal."""
    parameters = tuple(p.clone().requires_grad_() for p in parameters)
    signal = model(*parameters)
    gradients = torch.autograd.grad(signal.abs().square().sum(), parameters)
    values[f'{name}_signal'] = signal[::every]
    values.update({f'{name}_grad{i}': g for i, g in enumerate(gradients)})


shape = (2, 3)
m0 = torch.randn(shape, dtype=torch.complex64)
t1 = torch.rand(shape) * 2 + 0.3
t2 = torch.rand(shape) * 0.2 + 0.02
b1 = torch.polar(torch.rand(shape) * 0.4 + 0.8, torch.rand(shape) - 0.5)
t1_rho = torch.rand(shape) * 0.2 + 0.02
values.update(m0=m0, t1=t1, t2=t2, b1=b1, t1_rho=t1_rho)

# all basic blocks, with an acquisition after each of them
basic = EPGSequence()
for block in (
    RFBlock(1.0, 0.3),
    DelayBlock(0.01),
    GradientDephasingBlock(),
    RFBlock(torch.tensor([[0.5], [2.0]]), torch.tensor(-1.0)),
    InversionBlock(0.02),
    RFBlock(0.7, 0.0),
    T1RhoPrepBlock(0.04),
    RFBlock(0.4, 0.2),
    T2PrepBlock(0.1),
    RFBlock(0.6, 1.0),
    GradientDephasingBlock(),
):
    basic.append(block)
    basic.append(AcquisitionBlock())
states, signals = basic(Parameters(m0, t1, t2, b1, t1_rho), states=6)
values.update(basic_signal=torch.stack(signals), basic_states=states, basic_duration=basic.duration)

flip_angles, rf_phases = torch.rand(9) * 2, torch.rand(9) * 6 - 3
te, tr = torch.rand(9, 1, 1) * 0.01, torch.rand(9, 1, 1) * 0.04 + 0.01
values.update(flip_angles=flip_angles, rf_phases=rf_phases, te=te, tr=tr)
fisp = FispBlock(flip_angles[:, None, None], rf_phases[:, None, None], te, tr)
reference('fisp', lambda *p: torch.stack(fisp(Parameters(*p), states=10)[1]), m0, t1, t2, b1)
tse = TseBlock(flip_angles + 1, rf_phases, te=0.01)
reference('tse', lambda *p: torch.stack(tse(Parameters(*p), states=10)[1]), m0, t1, t2, b1)
values.update(fisp_duration=fisp.duration, tse_duration=tse.duration)

reference('mese', lambda *p: MultiEchoSpinEcho(flip_angles + 1, rf_phases, echo_time=0.015, n_states=12)(*p)[0], m0, t1, t2, b1)
reference('mese_no_b1', lambda *p: MultiEchoSpinEcho(flip_angles + 1, rf_phases)(*p)[0], m0, t1, t2)
acquisition_times = torch.arange(15) * 0.9 + torch.rand(15) * 0.1
values.update(acquisition_times=acquisition_times)
reference('cmrf', lambda *p: CardiacFingerprinting(acquisition_times)(*p)[0], m0[0, :2], t1[0, :2], t2[0, :2], every=11)
reference('neuro', lambda *p: NeuroMRF()(*p)[0], m0[1, :2], t1[1, :2], t2[1, :2], b1[1, :2].abs(), every=7)

dump('epg', **values)
