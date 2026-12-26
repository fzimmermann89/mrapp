"""Write reference values computed with the Python package as JSON fixtures for the TypeScript tests.

Fixture scripts call `dump('name', key=tensor, ...)`; the TypeScript tests read the file with `loadFixture('name')`.
Run a script from the root of this repository with the `mr2` Python package installed, e.g.
`python tests/fixtures/operators.py`.
"""

import json
from pathlib import Path

import numpy as np
import torch


def encode(value: torch.Tensor | np.ndarray | float | complex) -> dict:
    """Encode a tensor as shape, dtype and flat values; complex values are interleaved (re, im)."""
    array = np.ascontiguousarray(torch.as_tensor(value).detach().cpu().numpy())
    if np.iscomplexobj(array):
        dtype, flat = 'complex64', array.astype(np.complex64).view(np.float32).reshape(-1)
    elif array.dtype == bool:
        dtype, flat = 'bool', array.astype(np.int32).reshape(-1)
    elif np.issubdtype(array.dtype, np.integer):
        dtype, flat = 'int32', array.astype(np.int32).reshape(-1)
    else:
        dtype, flat = 'float32', array.astype(np.float32).reshape(-1)
    return {'shape': list(torch.as_tensor(value).shape), 'dtype': dtype, 'data': [float(v) for v in flat]}


def dump(name: str, **values: torch.Tensor | np.ndarray | float | complex) -> None:
    """Write `values` to `<name>.json` next to this file."""
    path = Path(__file__).parent / f'{name}.json'
    path.write_text(json.dumps({key: encode(value) for key, value in values.items()}))
    print(f'wrote {path} ({path.stat().st_size / 1024:.0f} kB)')
