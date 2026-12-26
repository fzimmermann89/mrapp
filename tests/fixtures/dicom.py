"""Write images as DICOM with `IData.to_dicom_folder` and store the images and the elements of the files.

`dicom.json` holds the images, `dicom_files.json` the files of each case in the DICOM JSON model of pydicom.
Run from the root of this repository with `python tests/fixtures/dicom.py` and the `mr2` Python package installed from
the sources of pull request 172,
which normalises all files of an image with the same value and clips values outside of the range of the pixels.
"""

import datetime
import json
import tempfile
from pathlib import Path

import pydicom
import torch
from dump import dump
from mr2.data import IData, IHeader, Rotation, SpatialDimension

torch.manual_seed(0)
RESOLUTION = SpatialDimension(3e-3, 1.5e-3, 1.1e-3)
DATETIME = datetime.datetime(2024, 3, 5, 14, 7, 9, 123000)


def along(dim: int, *values: float) -> torch.Tensor:
    """Values along dimension `dim` of a tensor with six dimensions."""
    return torch.tensor(values).reshape([-1 if d == dim else 1 for d in range(6)])


data = {
    'single': torch.randn(1, 1, 1, 4, 6, dtype=torch.complex64),
    'volume': torch.rand(1, 1, 3, 4, 6),
    'phases': 100 * torch.rand(2, 3, 1, 1, 4, 6),
    'coils': torch.randn(1, 2, 1, 4, 6, dtype=torch.complex64),
    # two files, which share the normalisation
    'files': torch.rand(2, 1, 3, 4, 6) * torch.tensor([1.0, 0.5]).reshape(2, 1, 1, 1, 1),
}
headers = {
    'single': IHeader(resolution=RESOLUTION, datetime=DATETIME),
    'volume': IHeader(
        resolution=RESOLUTION,
        te=[0.0123],
        ti=[0.3],
        fa=[0.2],
        tr=[1.5],
        position=SpatialDimension(torch.full((1, 1, 1, 1, 1), 0.01), torch.full((1, 1, 1, 1, 1), -0.0321), torch.full((1, 1, 1, 1, 1), 0.1)),
        orientation=Rotation.from_rotvec(torch.tensor([0.3, -0.5, 0.8]).reshape(1, 1, 1, 1, 1, 3)),
        patient_table_position=SpatialDimension(*(torch.full((1, 1, 1, 1, 1), v) for v in (0.25, 0.0, 0.01))),
        datetime=DATETIME,
    ),
    'phases': IHeader(
        resolution=RESOLUTION,
        te=along(1, 0.002, 0.004, 0.006),
        fa=along(0, 0.1, 0.2),
        tr=[0.01, 0.02],
        position=SpatialDimension(along(0, 0.01, 0.02), along(1, 0.0, -0.03, 0.05), along(0, 0.1)),
        orientation=Rotation.from_rotvec(torch.tensor([[1.0, 0.2, -0.4], [0.0, 0.0, 0.7]]).reshape(2, 1, 1, 1, 1, 1, 3)),
        datetime=DATETIME,
    ),
    'coils': IHeader(resolution=RESOLUTION, datetime=DATETIME),
    'files': IHeader(resolution=RESOLUTION, datetime=DATETIME),
}
options = {
    'single': {},
    'volume': {
        'series_description': 'volume',
        'reference_patient_table_position': SpatialDimension(*(torch.full((1, 1, 1, 1, 1), v) for v in (0.2, 0.0, 0.0))),
    },
    'phases': {'rescale_slope': 0.5, 'rescale_intercept': -2.0, 'normalize_data': False},
    'coils': {},
    'files': {},
}

files = {}
for name, image in data.items():
    idata = IData(image, headers[name])
    # Python writes five dimensions only: one folder for each index of further leading dimensions
    parts = [part.squeeze(0) for part in idata] if idata.ndim > 5 else [idata]
    files[name] = []
    for part in parts:
        with tempfile.TemporaryDirectory() as folder:
            part.to_dicom_folder(Path(folder) / name, **options[name])
            datasets = [pydicom.dcmread(file) for file in sorted((Path(folder) / name).iterdir())]
            files[name] += [{**dataset.file_meta.to_json_dict(), **dataset.to_json_dict()} for dataset in datasets]

dump('dicom', **data)
path = Path(__file__).parent / 'dicom_files.json'
path.write_text(json.dumps(files))
print(f'wrote {path} ({path.stat().st_size / 1024:.0f} kB)')
