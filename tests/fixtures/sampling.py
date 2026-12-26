"""Reference values for grid sampling, slice projection and interpolation."""

import sys
from itertools import product
from pathlib import Path

import torch
from dump import dump

# fixture scripts next to this one must not shadow installed packages of the same name
sys.path = [path for path in sys.path if Path(path).resolve() != Path(__file__).resolve().parent]

from mr2.data import Rotation, SpatialDimension  # noqa: E402
from mr2.operators import GridSamplingOp, SliceProjectionOp  # noqa: E402
from mr2.utils import interp, interpolate  # noqa: E402
from mr2.utils.slice_profiles import GaussianRFPulse, SincRFPulse, SliceGaussian, SliceInterpolate, SliceSmoothedRectangular  # noqa: E402

torch.manual_seed(0)
values = {}

# grid sampling: forward for all modes, gradients with respect to input and grid for linear interpolation
image2 = torch.randn(2, 2, 3, 4, dtype=torch.complex64)
grid2 = torch.rand(2, 2, 2, 2) * 2.6 - 1.3
image3 = torch.randn(1, 1, 2, 3, 4)
grid3 = torch.rand(1, 2, 2, 2, 3) * 2.6 - 1.3
weight2 = torch.randn(2, 2, 2, 2, dtype=torch.complex64)
weight3 = torch.randn(1, 1, 2, 2, 2)
values.update(image2=image2, grid2=grid2, image3=image3, grid3=grid3, weight2=weight2, weight3=weight3)
for mode, padding, align in product(('bilinear', 'nearest', 'bicubic'), ('zeros', 'border', 'reflection'), (True, False)):
    name = f'{mode}_{padding}_{int(align)}'
    with torch.no_grad():
        op2 = GridSamplingOp(None, grid2[..., 1], grid2[..., 0], SpatialDimension(1, 3, 4), mode, padding, align)
        values[f'forward2_{name}'] = op2(image2)[0]
        if mode != 'bicubic':
            op3 = GridSamplingOp(grid3[..., 2], grid3[..., 1], grid3[..., 0], SpatialDimension(2, 3, 4), mode, padding, align)
            values[f'forward3_{name}'] = op3(image3)[0]
    if mode != 'bilinear':
        continue
    for dim, image, grid, weight in ((2, image2, grid2, weight2), (3, image3, grid3, weight3)):
        image, grid = image.clone().requires_grad_(), grid.clone().requires_grad_()
        sampled = torch.view_as_complex(
            torch.stack(
                [
                    torch.nn.functional.grid_sample(part, grid, mode, padding, align)
                    for part in (image.real, image.imag if image.is_complex() else torch.zeros_like(image))
                ],
                -1,
            )
        )
        loss = (sampled * weight).abs().square().sum()
        grad_image, grad_grid = torch.autograd.grad(loss, (image, grid))
        values[f'gradimage{dim}_{name}'] = grad_image
        values[f'gradgrid{dim}_{name}'] = grad_grid

# grids from affine matrices, displacements, splines and velocities
affine = torch.tensor([[[0.9, 0.2, 0.1], [-0.1, 1.1, -0.05]], [[1.0, 0.0, 0.3], [0.1, 0.8, 0.0]]])
affine3 = torch.tensor([[0.9, 0.2, 0.1, 0.05], [-0.1, 1.1, -0.05, 0.0], [0.05, 0.0, 1.0, -0.1]])
displacement = torch.randn(2, 2, 3, 4)
control = torch.randn(2, 1, 5, 5)
velocity = torch.randn(3, 1, 2, 3, 4)
with torch.no_grad():
    values.update(affine=affine, affine3=affine3, displacement=displacement, control=control, velocity=velocity)
    values['affine_grid'] = GridSamplingOp.from_affine(affine, SpatialDimension(1, 3, 4), align_corners=False).grid
    values['affine3_grid'] = GridSamplingOp.from_affine(affine3, SpatialDimension(2, 3, 4)).grid
    op = GridSamplingOp.from_displacement(None, displacement[0], displacement[1])
    values['displacement_grid'] = op.grid
    values['displacement_back'] = op.to_displacement()
    op, dense = GridSamplingOp.from_bspline(
        None, control[0], control[1], SpatialDimension(1, 3, 4), SpatialDimension(1.0, 2.0, 2.0), return_displacement=True
    )
    values['bspline_displacement'] = dense
    values['bspline_grid'] = op.grid
    op = GridSamplingOp.from_stationary_velocity(velocity[0], velocity[1], velocity[2], squaring_steps=3)
    values['velocity_grid'] = op.grid
    op2d = GridSamplingOp.from_displacement(None, displacement[0, :1], displacement[1, :1], padding_mode='border')
    values['compose_3_2'] = (op @ op2d).grid
    values['compose_2_3'] = (op2d @ op).grid

# interpolation
query = torch.rand(3, 4) * 3 - 0.5
knots = torch.tensor([1.5, 0.0, 2.0, 0.7, 1.0])
knot_values = torch.randn(5)
data = torch.randn(2, 5, 6, dtype=torch.complex64)
values.update(query=query, knots=knots, knot_values=knot_values, data=data)
values['interp'] = interp(query, knots, knot_values)
values['interp_fill'] = interp(query, knots, knot_values, left=-1.0, right=3.0)
values['linear'] = interpolate(data, (7, 4), dim=(-2, -1))
values['linear_align'] = interpolate(data, (3, 4, 7), dim=(0, 1, 2), mode='linear', align_corners=True)
values['nearest'] = interpolate(data, (3, 8), dim=(-2, -1), mode='nearest')
values['area'] = interpolate(data.real, (2, 7), dim=(1, 2), mode='area')
values['cubic'] = interpolate(data, (8, 4), dim=(-2, -1), mode='cubic')
values['cubic_align'] = interpolate(data.real, (3, 9), dim=(-2, -1), mode='cubic', align_corners=True)

# slice projection
volume = torch.randn(3, 4, 5, dtype=torch.complex64)
rotations = Rotation.from_euler('xyz', torch.tensor([[10.0, 20.0, 30.0], [80.0, -15.0, 5.0]]), degrees=True)
shift = torch.tensor([0.4, -1.0])
offset = SpatialDimension(torch.tensor(0.5), torch.tensor(-0.3), torch.tensor(1.0))
measured = SliceInterpolate(torch.tensor([1.5, -1.5, 0.0, -0.7, 0.7]), torch.tensor([0.0, 0.0, 1.0, 0.8, 0.8]))
projections = {
    'default': SliceProjectionOp(SpatialDimension(3, 4, 5)),
    'rotated': SliceProjectionOp(SpatialDimension(3, 4, 5), SpatialDimension(1, 4, 3), rotations, shift, offset, SliceGaussian(1.5)),
    'profiles': SliceProjectionOp(
        SpatialDimension(3, 4, 5),
        SpatialDimension(1, 3, 3),
        rotations[0],
        slice_profile=[[SliceSmoothedRectangular(2.0, 1.0)], [measured]],
    ),
}
values.update(volume=volume, rotation_matrix=rotations.as_matrix())
for name, projection in projections.items():
    (slices,) = projection(volume if name == 'default' else volume.real)
    values[f'projection_{name}'] = slices
    values[f'projection_{name}_adjoint'] = projection.H(slices)[0]
values['rf_gauss'] = GaussianRFPulse(0.3)(flip_angle=0.5, duration=2e-3, dt=2.5e-4)
values['rf_sinc'] = SincRFPulse(3.0, 0.4)(flip_angle=torch.tensor([[0.5], [1.0]]), duration=2e-3, dt=2.5e-4)

dump('sampling', **values)
