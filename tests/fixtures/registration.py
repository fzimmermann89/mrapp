"""Reference values for the image registration."""

import torch
from dump import dump
from mr2.algorithms.image_registration import (
    affine_registration,
    correlation_registration,
    register_images,
    spline_registration,
)
from mr2.data import SpatialDimension


def blobs(n_y: int, n_x: int, shift_y: float = 0.0, shift_x: float = 0.0) -> torch.Tensor:
    """Three smooth blobs of shape (1, 1, 1, y, x), evaluated at positions shifted by the given number of voxels."""
    y, x = torch.meshgrid(torch.linspace(-1, 1, n_y), torch.linspace(-1, 1, n_x), indexing='ij')
    y, x = y + shift_y * 2 / (n_y - 1), x + shift_x * 2 / (n_x - 1)
    image = (
        torch.exp(-((y + 0.3) ** 2 / 0.07 + (x + 0.2) ** 2 / 0.11))
        + 0.8 * torch.exp(-((y - 0.25) ** 2 / 0.05 + (x - 0.3) ** 2 / 0.06))
        + 0.5 * torch.exp(-((y + 0.1) ** 2 / 0.03 + (x - 0.4) ** 2 / 0.04))
    )
    return image[None, None, None]


def blob3d(shift: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> torch.Tensor:
    """A smooth volume of shape (1, 1, 12, 14, 16), evaluated at positions shifted by the given number of voxels."""
    axes = [torch.linspace(-1, 1, n) + s * 2 / (n - 1) for n, s in zip((12, 14, 16), shift, strict=True)]
    z, y, x = torch.meshgrid(*axes, indexing='ij')
    volume = torch.exp(-((z + 0.25) ** 2 + 2 * (y - 0.1) ** 2 + 3 * (x + 0.15) ** 2) / 0.08) + 0.8 * torch.exp(
        -(2 * (z - 0.3) ** 2 + (y + 0.25) ** 2 + 2 * (x - 0.2) ** 2) / 0.05
    )
    return volume[None, None]


def center_displacement(operator) -> torch.Tensor:  # noqa: ANN001
    """Mean displacement (y, x) in the central half of the image."""
    displacement = operator.to_displacement()
    n_y, n_x = displacement.shape[-2:]
    return displacement[0, :, n_y // 4 : -n_y // 4, n_x // 4 : -n_x // 4].mean(dim=(-2, -1))


def as_zyx(shift: SpatialDimension) -> torch.Tensor:
    """Stack the components of a shift."""
    return torch.stack([shift.z, shift.y, shift.x], -1)


# shifts from the correlation
fixed, moving = blobs(33, 35), blobs(33, 35, 2.5, -4.0)
correlation_2d = as_zyx(correlation_registration(fixed, moving))
mask = torch.zeros(1, 1, 1, 33, 35)
mask[..., 4:-4, 4:-4] = 1
search_mask = torch.zeros(1, 1, 1, 33, 35, dtype=torch.bool)
search_mask[..., 16:, 11:24] = True
factor = torch.tensor([1 + 0.5j, 0.3 - 1j])[:, None, None, None]
correlation_masked = as_zyx(correlation_registration(fixed * factor, moving * factor, mask=mask, search_mask=search_mask))
correlation_3d = as_zyx(correlation_registration(blob3d(), blob3d((-1.0, 2.0, -1.5))))

# registrations: fixed(r) = moving(r + displacement)
moving = blobs(32, 32)
affine = affine_registration(blobs(32, 32, 1.5, -1.0), moving, window_size=9, max_iterations=30)
moving = blobs(48, 48)
spline = spline_registration(
    blobs(48, 48, 2.1, -1.3),
    moving,
    downsampling_factor=2,
    window_size=11,
    control_point_spacing=SpatialDimension(12.0, 12.0, 12.0),
    regularization_weight=0.001,
    max_iterations=40,
)
multi_level = register_images(
    blobs(48, 48, 2.1, -1.3),
    moving,
    spline_downsampling_factors=(2, 1),
    spline_window_sizes=(11, 9),
    spline_control_point_spacings=(SpatialDimension(16.0, 16.0, 16.0), SpatialDimension(12.0, 12.0, 12.0)),
    spline_regularization_weights=(0.01, 0.001),
    affine_downsampling_factor=2,
    affine_window_size=9,
    spline_max_iterations=20,
)

dump(
    'registration',
    correlation_2d=correlation_2d,
    correlation_masked=correlation_masked,
    correlation_3d=correlation_3d,
    affine=center_displacement(affine),
    spline=center_displacement(spline),
    multi_level=center_displacement(multi_level),
)
print(correlation_2d, correlation_masked, correlation_3d)
print(center_displacement(affine), center_displacement(spline), center_displacement(multi_level))
