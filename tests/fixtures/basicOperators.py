"""Reference values for the basic operators and the reshaping helpers."""

import torch
from dump import dump
from einops import rearrange
from mr2.operators import (
    AveragingOp,
    CasoratiOp,
    ConstraintsOp,
    DensityCompensationOp,
    DownSamplingOp,
    EinsumOp,
    FiniteDifferenceOp,
    Jacobian,
    MagnitudeOp,
    MultiBandOp,
    PatchOp,
    PhaseOp,
    RearrangeOp,
    SymmetrizedGradientOp,
)
from mr2.operators.Operator import Operator
from mr2.utils.pad_or_crop import pad_or_crop
from mr2.utils.sliding_window import sliding_window

torch.manual_seed(0)
values: dict[str, torch.Tensor] = {}

# element-wise operators
x = torch.randn(2, 3, dtype=torch.complex64)
values['x'] = x
values['magnitude'] = MagnitudeOp()(x)[0]
values['phase'] = PhaseOp()(x)[0]
bounds = ((-1.0, 2.0), (0.5, None), (None, 1.5), (None, None))
constraints = ConstraintsOp(bounds, beta_sigmoid=2.0, beta_softplus=0.5)
r = torch.randn(5)
constrained = constraints(x, r, r, r)
values['r'] = r
for i, value in enumerate(constrained):
    values[f'constrained{i}'] = value
for i, value in enumerate(constraints.inverse(*constrained)):
    values[f'unconstrained{i}'] = value

# einsum based operators
matrix = torch.randn(2, 4, 3, dtype=torch.complex64)
vector = torch.randn(2, 2, 3, dtype=torch.complex64)
values['matrix'] = matrix
values['vector'] = vector
values['einsum'] = EinsumOp(matrix)(vector)[0]
values['einsum_adjoint'] = EinsumOp(matrix).H(values['einsum'])[0]
real_matrix = torch.randn(4, 3)
values['real_matrix'] = real_matrix
values['einsum_mixed'] = EinsumOp(real_matrix, 'i j, ... j -> ... i')(vector)[0]
dcf = torch.rand(2, 3)
values['dcf'] = dcf
values['dcf_out'] = DensityCompensationOp(dcf)(x)[0]
values['dcf_sqrt'] = DensityCompensationOp(dcf).sqrt()(x)[0]
k = torch.arange(-2, 2).float().reshape(1, 1, 4, 1).expand(2, 1, 1, 4, 2)
slices = torch.randn(2, 3, 2, 1, 4, 2, dtype=torch.complex64)
multiband = MultiBandOp.from_caipi(k, multiband_factor=3, fov_shift_factor=3)
values['multiband_x'] = slices
values['multiband'] = multiband(slices)[0]

# rearranging
y = torch.randn(2, 2, 4, 6)
values['y'] = y
values['rearrange_op'] = RearrangeOp('... h w -> ... (w h)', {'h': 4, 'w': 6})(y)[0]
values['rearrange_split'] = rearrange(y, 'b c (p h) w -> p w 1 (b c) h', p=2)
values['rearrange_ellipsis'] = rearrange(y, 'a ... w -> (...) 1 w a')
values['casorati'] = CasoratiOp(dim=0, domain_size=(4, 6))(y)[0]
values['casorati_joint'] = CasoratiOp(dim=-1, domain_size=(2, 2), joint_dims=(1, 0))(y)[0]

# averaging and resampling
idx = ([0, 1, -1], slice(1, None, 2), torch.tensor([True, False, False, True, False, True]), torch.tensor([2]))
values['averaging'] = AveragingOp(dim=-1, idx=idx, domain_size=6)(y)[0]
values['averaging_adjoint'] = AveragingOp(dim=-1, idx=idx, domain_size=6).H(values['averaging'])[0]
values['averaging_all'] = AveragingOp(dim=1)(y)[0]
down = DownSamplingOp(dim=(-1, 2), domain_shape=(6, 4), range_shape=(4, 3))
values['down'] = down(y)[0]
values['down_adjoint'] = down.H(values['down'])[0]
down_aligned = DownSamplingOp(dim=(-2,), domain_shape=(4,), range_shape=(3,), align_corners=True)
values['down_aligned'] = down_aligned(y)[0]
values['up'] = DownSamplingOp(dim=1, domain_shape=(2,), range_shape=(3,))(y)[0]

# finite differences
f = torch.randn(3, 4, dtype=torch.complex64)
values['f'] = f
for mode in ('forward', 'backward', 'central', 'second_difference'):
    for pad_mode in ('zeros', 'circular'):
        op = FiniteDifferenceOp(dim=(-1, 0), mode=mode, pad_mode=pad_mode)  # type: ignore[arg-type]
        values[f'fd_{mode}_{pad_mode}'] = op(f)[0]
values['fd_adjoint'] = FiniteDifferenceOp(dim=(-1, 0), mode='central').H(values['fd_central_zeros'])[0]
v = torch.randn(2, 3, 4)
values['v'] = v
values['symmetrized'] = SymmetrizedGradientOp(dim=(-2, -1))(v)[0]
values['symmetrized_circular'] = SymmetrizedGradientOp(dim=(1, -1), mode='forward', pad_mode='circular')(v)[0]
for mode in ('constant', 'reflect', 'replicate', 'circular'):
    values[f'pad_{mode}'] = pad_or_crop(f, (5, 2), dim=(0, -1), mode=mode, value=1.5)  # type: ignore[arg-type]

# patches
values['window'] = sliding_window(y, (2, 3), dim=(1, -1), stride=(1, 2), dilation=(1, 2))
patch_overlap = PatchOp(dim=(-1, 2), patch_size=(3, 2), stride=(2, 1), dilation=(1, 2))
values['patch_overlap'] = patch_overlap(y)[0]
values['patch_overlap_adjoint'] = patch_overlap.H(values['patch_overlap'])[0]
patch_tiles = PatchOp(dim=(2, 3), patch_size=(2, 3))
values['patch_tiles'] = patch_tiles(y)[0]
patch_grid = PatchOp(dim=-1, patch_size=4, stride=1, flatten_patches=False)
values['patch_grid_adjoint'] = patch_grid.H(patch_grid(y)[0])[0]


class Nonlinear(Operator[torch.Tensor, tuple[torch.Tensor]]):
    """A small nonlinear operator."""

    def __call__(self, a: torch.Tensor) -> tuple[torch.Tensor]:
        """Apply the operator."""
        return super().__call__(a)

    def forward(self, a: torch.Tensor) -> tuple[torch.Tensor]:
        """Apply the operator."""
        return ((a.sin() * a.flip(-1)).cumsum(0) + a**3,)


x0 = torch.randn(3, 4)
tangent = torch.randn(3, 4)
jacobian = Jacobian(Nonlinear(), x0)
values['x0'] = x0
values['tangent'] = tangent
values['jvp'] = jacobian(tangent)[0]
values['vjp'] = jacobian.H(tangent)[0]
values['taylor'] = jacobian.taylor(x0 + 0.1 * tangent)[0]
values['gauss_newton'] = jacobian.gauss_newton(tangent)[0]
values['value_at_x0'] = jacobian.value_at_x0[0]

dump('basicOperators', **{key: value.contiguous() for key, value in values.items()})
