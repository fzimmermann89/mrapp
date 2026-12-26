"""Reference values of the phantoms for the TypeScript tests."""

import torch
from dump import dump
from mr2.data import SpatialDimension
from mr2.phantoms import EllipsePhantom
from mr2.phantoms.coils import birdcage_2d
from mr2.phantoms.phantom_elements import EllipseParameters

torch.manual_seed(0)
ky = torch.arange(-5, 5).reshape(1, 1, 1, 10, 1).float()
kx = torch.arange(-8, 8).reshape(1, 1, 1, 1, 16).float()
angle = torch.linspace(0, torch.pi, 7).reshape(1, 1, 1, 7, 1)
radius = torch.linspace(-40.3, 40.3, 21)
ellipses = [EllipseParameters(-0.1, 0.15, 0.33, 0.21, 1.5), EllipseParameters(0.2, -0.2, 0.07, 0.12, -0.5)]
x = torch.cat([torch.linspace(-60, 60, 121), torch.tensor([0.0, 1e-6, 7.99, 8.0, 8.01, 250.0])])
dump(
    'phantoms',
    ky=ky,
    kx=kx,
    kspace_cartesian=EllipsePhantom().kspace(ky, kx),
    ky_radial=radius * torch.sin(angle),
    kx_radial=radius * torch.cos(angle),
    kspace_radial=EllipsePhantom(ellipses).kspace(radius * torch.sin(angle), radius * torch.cos(angle)),
    image=EllipsePhantom().image_space(SpatialDimension(1, 14, 11)),
    image_ellipses=EllipsePhantom(ellipses).image_space(SpatialDimension(1, 9, 16)),
    birdcage=birdcage_2d(4, SpatialDimension(1, 8, 5)),
    birdcage_options=birdcage_2d(3, SpatialDimension(1, 7, 10), relative_radius=0.8, normalize_with_rss=False),
    x=x,
    bessel_j1=torch.special.bessel_j1(x.double()),
)
