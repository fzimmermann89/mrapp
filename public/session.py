"""The reconstruction worker owns one measurement and one image."""

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from exports import export_image, script
from mr2.data import IData
from pyodide.http import pyfetch
from reconstruction import describe, method, read_measurement
from tqdm import tqdm

tqdm.monitor_interval = 0


def load(path, trajectory, noise=None, pulseq=None):
    global raw, image
    image = raw = None
    kind = {".mr2": "mr2", ".dat": "twix"}.get(Path(path).suffix, "ismrmrd")
    raw = read_measurement(path, trajectory, noise, pulseq)
    return dict(format=kind, shape=list(raw.data.shape))


async def run(params, source):
    global recipe
    module = method(params.pop("algorithm"), source)
    assets = tuple(getattr(module, "assets", ()))
    recipe = (source, params.copy(), assets)
    for asset in assets:
        path = Path(asset)
        if path.name != asset:
            raise ValueError("Method assets must be local filenames")
        if not path.exists():
            response = await pyfetch(asset)
            response.raise_for_status()
            path.write_bytes(await response.bytes())
    return reconstruct(module, params)


@torch.no_grad()
def reconstruct(module, params):
    global image
    start = time.perf_counter()
    image = None
    result = module.run(raw.clone(), module.Params(**params))
    if not isinstance(result, IData):
        raise TypeError("run must return MR2 IData")
    image = result.cpu()
    return dict(seconds=time.perf_counter() - start, shape=list(image.data.shape))


def volume(batch, display):
    data = image.data[tuple(batch)].numpy(force=True)
    component = display["component"]
    if "coil" not in display and component == "magnitude":
        return np.linalg.norm(data, axis=0)
    return {
        "magnitude": np.abs,
        "phase": np.angle,
        "real": np.real,
        "imaginary": np.imag,
    }[component](data[display.get("coil", 0)])


def plane(batch, display, orientation, index):
    values = np.take(
        volume(batch, display), index, axis=["yx", "zx", "zy"].index(orientation)
    )
    return dict(
        data=np.ascontiguousarray(values, dtype="f").ravel(), shape=list(values.shape)
    )


def stats(batch, display):
    data = volume(batch, display)
    finite = data[np.isfinite(data)]
    if not finite.size:
        raise ValueError("No finite pixels")
    lo, p1, p99, hi = np.percentile(finite, [0.1, 1, 99, 99.9]).tolist()
    histogram, edges = np.histogram(finite, 128)
    extent = [float(edges[0]), float(edges[-1])]
    return dict(
        p01=p1,
        p99=p99,
        robust=[lo, hi] if hi > lo else extent,
        extent=extent,
        histogram=histogram.tolist(),
        spacing=[float(x) * 1000 for x in image.header.resolution.zyx],
        batch_labels=[f"Dimension {i + 1}" for i in range(len(batch))],
        map_labels=[],
        map_axis=None,
    )


def encode(data, mask=None):
    data = np.nan_to_num(data)
    mag = np.abs(data)
    db = 1 + np.log10(np.maximum(mag / (mag.max() or 1), 1e-4)) / 4
    channels = [db, (np.angle(data) / np.pi + 1) / 2]
    if mask is not None:
        channels.append(mask)
    return np.rint(np.stack(channels) * 255).astype("uint8").ravel()


def coords(indices):
    return [
        t.expand(raw.data.shape)[tuple(indices)].numpy(force=True)
        for t in (raw.traj.kz, raw.traj.ky, raw.traj.kx)
    ]


def kspace(indices):
    shape = list(raw.data.shape)
    batch, coil, part = (
        (indices[:-2], *indices[-2:]) if indices else ([0] * (len(shape) - 4), 0, 0)
    )
    data = raw.data[tuple(batch) + (coil,)].numpy(force=True)
    cartesian = (
        raw.traj.ky.shape[-1] == 1
        and raw.traj.kz.shape[-1] == 1
        and raw.traj.kx.shape[-2] == 1
    )
    mask = None
    if cartesian:
        dims = list(raw.header.encoding_matrix.zyx)
        z, y, x = [
            np.rint(c).astype(int) + n // 2
            for c, n in zip(coords([*batch, coil]), dims)
        ]
        if not indices:
            part = dims[0] // 2
        selected = (z == part) & (y >= 0) & (y < dims[1]) & (x >= 0) & (x < dims[2])
        loc = (y[selected], x[selected])
        values = np.zeros(dims[1:], dtype=data.dtype)
        mask = np.zeros_like(values, dtype=bool)
        mask[loc] = True
        values[loc] = data[selected]
        shape[-3:] = dims
    else:
        values = data[part]
    return dict(
        shape=shape,
        indices=[*batch, coil, part],
        display=list(values.shape),
        stride=[1, 1],
        origin=[0, 0],
        cartesian=cartesian,
        mask=mask is not None,
        pixels=encode(values, mask),
    )


def trajectory(batch, partition, coil=None):
    indices = [*batch, coil or 0, partition]
    z, y, x = coords(indices)
    step = max(1, int(np.ceil(x.size / 262144)))
    points = np.stack((x, y), axis=-1)[::step]
    result = dict(
        display=list(points.shape[:2]),
        projection=bool(np.ptp(z)),
        readouts=x.shape[0],
        subsampled=step > 1,
        points=points.astype("f").ravel(),
    )
    if coil is not None:
        values = raw.data[tuple(indices)].numpy(force=True)
        result.update(
            shape=list(raw.data.shape), indices=indices, values=encode(values[::step])
        )
    return result


def dicom(name):
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder) / "dicom"
        image.to_dicom_folder(folder, series_description=name)
        return [p.read_bytes() for p in sorted(Path(folder).iterdir()) if p.is_file()]


async def request(action, payload):
    args = json.loads(payload)
    if action == "run":
        return await run(**args)
    actions = dict(
        load=load,
        slice=plane,
        stats=stats,
        kspace=kspace,
        trajectory=trajectory,
        dicom=dicom,
        export_image=lambda format: export_image(image, format),
        script=lambda filenames: script(recipe[0], recipe[1], filenames, recipe[2]),
        describe=describe,
    )
    return actions[action](**args)
