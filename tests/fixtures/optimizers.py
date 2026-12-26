"""Reference values for the optimizers."""

import torch
from dump import dump
from mr2.algorithms.optimizers import adam, bicg, lbfgs


def rosenbrock(x: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor]:
    """Rosenbrock function of a real and a complex parameter."""
    y = z.real + 0.5 * z.imag**2
    return ((1 - x) ** 2 + 100 * (y - x**2) ** 2,)


x0, z0 = torch.tensor(-1.2), torch.tensor(1.0 + 0.5j)
adam_x, adam_z = adam(rosenbrock, (x0, z0), max_iterations=20, learning_rate=0.05)
adamw_x, adamw_z = adam(
    rosenbrock, (x0, z0), max_iterations=20, learning_rate=0.05, weight_decay=0.1, decoupled_weight_decay=True, amsgrad=True
)
lbfgs_x, lbfgs_z = lbfgs(rosenbrock, (x0, z0), max_iterations=8)


def recorded(f, losses: list[float]):
    """`f`, with the value of each evaluation appended to `losses`."""

    def evaluate(*x: torch.Tensor) -> tuple[torch.Tensor]:
        (value,) = f(*x)
        losses.append(value.item())
        return (value,)

    return evaluate


# all evaluations of the objective: with the line search, limited evaluations, a fixed step, and for 16 exponential
# decays that are fitted in one batch
decay_times = torch.linspace(0.1, 2, 6)[:, None]
decay_data = (1 + torch.arange(16) / 16) * torch.exp(-decay_times * (0.5 + torch.arange(16) / 8))


def decay(amplitude: torch.Tensor, rate: torch.Tensor) -> tuple[torch.Tensor]:
    return ((amplitude * torch.exp(-decay_times * rate) - decay_data).square().sum(),)


traces: dict[str, list[float]] = {'search': [], 'limited': [], 'fixed': [], 'batch': []}
lbfgs(recorded(rosenbrock, traces['search']), (x0, z0), max_iterations=8)
limited = lbfgs(recorded(rosenbrock, traces['limited']), (x0, z0), max_iterations=6, max_evaluations=7)
fixed = lbfgs(recorded(rosenbrock, traces['fixed']), (x0, z0), max_iterations=6, line_search_fn=None, learning_rate=1e-3)
batch = lbfgs(recorded(decay, traces['batch']), (torch.ones(16), torch.ones(16)), max_iterations=30)

torch.manual_seed(0)
matrix = torch.randn(6, 6, dtype=torch.complex64) + 4 * torch.eye(6)
rhs = torch.randn(6, dtype=torch.complex64)
(bicg_solution,) = bicg(lambda x: (matrix @ x,), (rhs,), max_iterations=3, tolerance=1e-12)

dump(
    'optimizers',
    adam=torch.stack([adam_x + 0j, adam_z]),
    adamw=torch.stack([adamw_x + 0j, adamw_z]),
    lbfgs=torch.stack([lbfgs_x + 0j, lbfgs_z]),
    matrix=matrix,
    rhs=rhs,
    bicg=bicg_solution,
    lbfgs_limited=torch.stack([limited[0] + 0j, limited[1]]),
    lbfgs_fixed=torch.stack([fixed[0] + 0j, fixed[1]]),
    lbfgs_batch=torch.stack(batch),
    decay_times=decay_times,
    decay_data=decay_data,
    **{f'trace_{name}': torch.tensor(losses) for name, losses in traces.items()},
)
