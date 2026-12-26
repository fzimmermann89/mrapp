"""Parameter mapping with the Python package for the cases of tests/fit.ts: timings, errors and reference maps.

Usage: PYTHONPATH=../src python tests/fixtures/fit.py [cpu|cuda] [threads] [--write DIR] [--size N] [--only case,...] [--quick 1]

With `--write` the noisy data and the estimated maps are stored as raw little endian float32 files in DIR, which
`tests/fit.ts` reads to fit the same data and to compare its maps. `--quick 1` is the version of the
tests: a cardiac fingerprinting dictionary with steps that are 8 times larger and 2 iterations of its fit.
"""

import json
import math
import sys
import time
from pathlib import Path

import torch
from mr2.algorithms.optimizers import lbfgs
from mr2.operators import AveragingOp, ConstraintsOp, DictionaryMatchOp, MagnitudeOp
from mr2.operators.functionals import MSE
from mr2.operators.models import (
    WASABI,
    CardiacFingerprinting,
    InversionRecovery,
    MonoExponentialDecay,
    TransientSteadyStateWithPreparation,
)

args = [a for a in sys.argv[1:] if not a.startswith('--')]
flags = {sys.argv[i][2:]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith('--')}
args = [a for a in args if a not in flags.values()]
device = args[0] if args else 'cpu'
if len(args) > 1:
    torch.set_num_threads(int(args[1]))
size = int(flags.get('size', 256))
only = flags.get('only', '').split(',') if 'only' in flags else None
write = Path(flags['write']) if 'write' in flags else None
quick = 'quick' in flags
NOMINAL_FLIP_ANGLE = math.radians(5)


def grid(n):
    """Coordinates `u` along x and `v` along y in [0, 1], each of shape `(n, n)`."""
    line = torch.linspace(0, 1, n)
    return line.expand(n, n), line[:, None].expand(n, n)


def noisy(signal, sigma, seed):
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(*signal.shape, 2, generator=generator) * sigma
    return signal + torch.view_as_complex(noise)


def cmrf_model():
    """Cardiac fingerprinting with the sliding window average of the reconstruction: 3 images per block."""
    idx_in_block = torch.arange(47).unfold(0, 20, 10)
    split_indices = (47 * torch.arange(15)[:, None, None] + idx_in_block).flatten(end_dim=1)
    return AveragingOp(dim=0, idx=split_indices) @ CardiacFingerprinting()


def t1():
    u, v = grid(size)
    truth = (0.5 + u, 0.3 + 2.2 * v)
    model = InversionRecovery(torch.linspace(0.05, 4, 12))
    data = noisy(model(*truth)[0], 0.02, 1)

    def solve(data):
        dictionary = DictionaryMatchOp(model.to(data.device), 0).append(
            torch.ones(1, device=data.device), torch.linspace(0.1, 3.0, 100, device=data.device)
        )
        start = dictionary(data.real)
        constraints = ConstraintsOp(((None, None), (0.05, 4.0)))
        functional = MSE(data.abs(), divide_by_n=False) @ MagnitudeOp() @ model.to(data.device) @ constraints
        return constraints(*lbfgs(functional, constraints.inverse(*start)))

    return truth, data, solve


def t2star():
    u, v = grid(size)
    truth = ((0.5 + u) * torch.exp(2j * math.pi * v), 0.01 + 0.05 * v)
    model = MonoExponentialDecay(torch.linspace(0.002, 0.04, 8))
    data = noisy(model(*truth)[0], 0.02, 2)

    def solve(data):
        constraints = ConstraintsOp(((None, None), (0.001, 0.2)))
        functional = MSE(data, divide_by_n=False) @ model.to(data.device) @ constraints
        start = (data[0], torch.full(data.shape[1:], 0.03, device=data.device))
        return constraints(*lbfgs(functional, constraints.inverse(*start)))

    return truth, data, solve


def transient():
    u, v = grid(size)
    truth = (0.5 + u, 0.3 + 1.7 * v, NOMINAL_FLIP_ANGLE * (0.8 + 0.4 * u))
    model = TransientSteadyStateWithPreparation(
        torch.linspace(0, 3, 40), 0.005, m0_scaling_preparation=-1, delay_after_preparation=0.02
    )
    data = noisy(model(*truth)[0], 0.01, 3).abs()

    def solve(data):
        constraints = ConstraintsOp(((None, None), (0.05, 3.0), (NOMINAL_FLIP_ANGLE * 0.5, NOMINAL_FLIP_ANGLE * 1.5)))
        functional = MSE(data, divide_by_n=False) @ MagnitudeOp() @ model.to(data.device) @ constraints
        start = (data[0], torch.ones_like(data[0]), torch.full_like(data[0], NOMINAL_FLIP_ANGLE))
        return constraints(*lbfgs(functional, constraints.inverse(*start)))

    return truth, data, solve


def wasabi():
    u, v = grid(size)
    truth = (-40 + 80 * u, 0.8 + 0.4 * v, 0.8 + 0.4 * u * v, 1.5 + 0.5 * v)
    model = WASABI(torch.linspace(-240, 240, 31))
    data = noisy(model(*truth)[0], 0.01, 4).real

    def solve(data):
        # the sigmoid also scales the shift in Hz to the order of the other parameters
        constraints = ConstraintsOp(((-300.0, 300.0), (0.3, 2.0), (None, None), (0.0, 5.0)))
        functional = MSE(data, divide_by_n=False) @ model.to(data.device) @ constraints
        ones = torch.ones_like(data[0])
        b0_start = model.offsets.to(data.device)[data.argmin(0)]  # the offset of the smallest signal
        return constraints(*lbfgs(functional, constraints.inverse(b0_start, ones, ones, 2 * ones)))

    return truth, data, solve


def cmrf_keys(device):
    coarse = 8 if quick else 1
    t1_keys = torch.arange(0.05, 2, 0.01 * coarse, device=device)[:, None]
    t2_keys = torch.arange(0.006, 0.2, 0.002 * coarse, device=device)[None, :]
    return torch.tensor(1.0, device=device), t1_keys, t2_keys


def cmrf_truth(n):
    """M0, T1 and T2, which vary along both directions so that no row or column of a map is constant."""
    u, v = grid(n)
    return ((0.5 + u) * torch.exp(2j * math.pi * v), 0.2 + 0.8 * (u + v), 0.02 + 0.08 * (1 + u - v))


def cmrf_match():
    truth = cmrf_truth(size // 2)
    data = noisy(cmrf_model()(*truth)[0], 0.002, 5)

    def solve(data):
        dictionary = DictionaryMatchOp(cmrf_model().to(data.device), index_of_scaling_parameter=0)
        dictionary.append(*cmrf_keys(data.device))
        return dictionary(data)

    return truth, data, solve


def cmrf_fit():
    truth = cmrf_truth(size // 4)
    data = noisy(cmrf_model()(*truth)[0], 0.002, 6)

    def solve(data):
        model = cmrf_model().to(data.device)
        dictionary = DictionaryMatchOp(model, index_of_scaling_parameter=0).append(*cmrf_keys(data.device))
        constraints = ConstraintsOp(((None, None), (0.02, 3.0), (0.002, 0.5)))
        functional = MSE(data, divide_by_n=False) @ model @ constraints
        iterations = 2 if quick else 10
        start = constraints.inverse(*dictionary(data))
        return constraints(*lbfgs(functional, start, max_iterations=iterations, max_evaluations=iterations + 2))

    return truth, data, solve


def raw(x):
    x = x.detach().cpu().contiguous()
    return (torch.view_as_real(x) if x.is_complex() else x).float().numpy().tobytes()


print(f'torch {torch.__version__}, {device}, {torch.get_num_threads()} threads, size {size}', file=sys.stderr)
for case in (t1, t2star, transient, wasabi, cmrf_match, cmrf_fit):
    name = case.__name__
    if only and name not in only:
        continue
    truth, data, solve = case()
    data = data.to(device)
    best = math.inf
    for _ in range(3):
        if device == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        maps = solve(data)
        if device == 'cuda':
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    row = {'case': name, 'voxels': truth[0].numel(), 'seconds': round(best, 3)}
    if device == 'cuda':
        row['peakMemoryMB'] = round(torch.cuda.max_memory_allocated() / 2**20)
    for k, (estimate, reference) in enumerate(zip(maps, truth, strict=True)):
        error = (estimate.detach().cpu() - reference).abs() / reference.abs().mean()
        row[f'medianError{k}'] = round(error.median().item(), 5)
        row[f'meanError{k}'] = round(error.mean().item(), 5)
    print(json.dumps(row))
    if write:
        write.mkdir(parents=True, exist_ok=True)
        (write / f'{name}_data.bin').write_bytes(raw(data))
        for k, estimate in enumerate(maps):
            (write / f'{name}_map{k}.bin').write_bytes(raw(estimate))
