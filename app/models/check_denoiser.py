"""Check the exported denoiser against PyTorch and write the reference of the end-to-end test.

Usage: python check_denoiser.py <checkpoint> <clean images .npy (image, y, x)> <exported file ...>
           [--measurements <file ...>]

Needs `onnxruntime` next to what `export_denoiser.py` needs. Prints the difference between each exported file in
onnxruntime on the CPU and PyTorch for several sizes, noise levels and kinds, and PSNR and SSIM of the clean images
after noise was added and removed. For each measurement it stores the direct reconstruction of MRtwo and its denoised
image as MRui computes it in `../e2e/denoiser.json`, which `e2e/run.mjs` compares the app to.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import onnxruntime
import torch
import torch.nn.functional as F
from export_denoiser import STRIDE, load
from mr2.algorithms.reconstruction import DirectReconstruction
from mr2.data import KData
from mr2.data.traj_calculators import KTrajectoryCartesian

FOLDER = Path(__file__).parent
KINDS = {1: 'T1w complex', 2: 'T2w complex coilwise', 3: 'T2w complex', 4: 'FLAIR complex coilwise', 10: 'T2w magnitude'}
# what the end-to-end test sets in the app: 2 % noise, T2-weighted, complex input, sharp head
DEFAULT = {'noise_percent': 2.0, 'contrast': 't2w', 'sharp': True}


def onnx_model(file: str):
    session = onnxruntime.InferenceSession(file, providers=['CPUExecutionProvider'])

    def run(x: torch.Tensor, sigma: float, kind: int) -> list[torch.Tensor]:
        feeds = {'x': x.numpy(), 'sigma': np.asarray(sigma, np.float32), 'kind': np.asarray(kind, np.int32)}
        return [torch.from_numpy(y) for y in session.run(None, feeds)]

    return run


def denoise(model, image: torch.Tensor, sigma: float, kind: int) -> torch.Tensor:
    """Denoise complex planes `(batch, y, x)` with both heads `(head, batch, y, x)`, padded to the stride of the network as MRui and the app do."""
    h, w = image.shape[-2:]
    dy, dx = (-h) % STRIDE, (-w) % STRIDE
    padding = (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2)
    channels = torch.view_as_real(image).movedim(-1, 1).float()
    padded = F.pad(channels, padding, mode='reflect' if min(h, w) > 8 else 'replicate')
    clean = torch.stack(tuple(model(padded, torch.tensor(sigma), torch.tensor(kind, dtype=torch.int32))))
    clean = clean[..., dy // 2 : dy // 2 + h, dx // 2 : dx // 2 + w]
    return torch.complex(clean[:, :, 0], clean[:, :, 1])


def image_scale(image: torch.Tensor) -> torch.Tensor:
    """The reference intensity of MRui: the 99th percentile of the magnitude."""
    values = image.abs().flatten()
    return values[:: 1 + values.numel() // 1_000_000].quantile(0.99)


def noisy(clean: torch.Tensor, sigma: float) -> torch.Tensor:
    return clean + sigma * torch.randn(clean.shape, dtype=torch.complex64) * 2**0.5


def psnr(image: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    """Of each complex image `(image, y, x)`, with the maximum of the clean image as peak."""
    return 10 * torch.log10(clean.abs().amax((-2, -1)) ** 2 / (image - clean).abs().square().mean((-2, -1)))


def ssim(image: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    """Mean structural similarity of the magnitudes of each image, with a Gaussian window of 11 pixels and sigma 1.5."""
    window = torch.exp(-torch.arange(-5, 6) ** 2 / (2 * 1.5**2))
    window = (window[:, None] * window / window.sum() ** 2)[None, None]
    a, b = image.abs()[:, None], clean.abs()[:, None]
    mean = lambda x: F.conv2d(x, window)  # noqa: E731
    c1, c2 = (0.01 * b.amax((-2, -1), keepdim=True)) ** 2, (0.03 * b.amax((-2, -1), keepdim=True)) ** 2
    ma, mb = mean(a), mean(b)
    va, vb, vab = mean(a * a) - ma * ma, mean(b * b) - mb * mb, mean(a * b) - ma * mb
    return ((2 * ma * mb + c1) * (2 * vab + c2) / ((ma * ma + mb * mb + c1) * (va + vb + c2))).mean((1, 2, 3))


def agreement(models: dict, clean: torch.Tensor) -> None:
    names = list(models)[1:]
    print('\nONNX (onnxruntime, CPU) against PyTorch (CPU), both heads: maximum absolute error / relative L2 error, largest of the listed cases')
    print('| varied | value | cases | ' + ' | '.join(names) + ' |\n|' + ' --- |' * (3 + len(names)))
    sizes = [(1, 8, 8), (2, 64, 64), (3, 64, 80), (2, 100, 75), (1, 136, 150), (1, 17, 250), (2, 256, 256), (1, 320, 240)]
    sigmas = [0.002, 0.02, 0.1, 1.0, 10.0]
    rows: dict[tuple[str, str], list] = {}
    for batch, h, w in sizes:
        # the first image at this size with a smooth phase, at the intensity that MRui gives the network
        y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing='ij')
        image = (F.interpolate(clean[:1, None], (h, w), mode='bilinear')[0, 0] * torch.exp(1j * (x + y * y))).expand(batch, h, w)
        for sigma in sigmas:
            for kind in KINDS:
                x_in = noisy(image, sigma)
                x_in = x_in.abs().to(x_in.dtype) if kind >= 9 else x_in
                outputs = {name: denoise(model, x_in, sigma, kind) for name, model in models.items()}
                errors = []
                for name in names:
                    difference = outputs[name] - outputs['torch']
                    errors += [float(difference.abs().max()), float(difference.norm() / outputs['torch'].norm())]
                for key in (('size (batch, y, x)', f'{batch}, {h}, {w}'), ('sigma', f'{sigma}'), ('kind', f'{kind} {KINDS[kind]}'), ('all', '')):
                    rows.setdefault(key, []).append(errors)
    for (varied, value), errors in rows.items():
        worst = np.max(errors, axis=0)
        print(f'| {varied} | {value} | {len(errors)} | ' + ' | '.join(f'{a:.1e} / {b:.1e}' for a, b in zip(worst[::2], worst[1::2], strict=True)) + ' |')


def quality(models: dict, clean: torch.Tensor) -> None:
    names = list(models)
    print(f'\nPSNR in dB / SSIM of {len(clean)} clean images with complex noise, before and after denoising: mean over the images')
    print('| noise (% of p99) | kind | head | noisy | ' + ' | '.join(names) + ' |\n|' + ' --- |' * (4 + len(names)))
    image = clean.to(torch.complex64)
    loss = {name: 0.0 for name in names}
    for percent in (1, 2, 5, 10, 20):
        x = noisy(image, percent / 100)
        for kind in (3, 2, 10):
            x_in = x.abs().to(x.dtype) if kind >= 9 else x
            heads = {name: denoise(model, x_in, percent / 100, kind) for name, model in models.items()}
            for sharp in (False, True):
                results = {name: y[int(sharp)].real.clamp_min(0) if kind >= 9 else y[int(sharp)] for name, y in heads.items()}
                for name in names:
                    loss[name] = max(loss[name], float((psnr(results[names[1]], image) - psnr(results[name], image)).max()))
                values = ' | '.join(f'{float(psnr(y, image).mean()):.3f} / {float(ssim(y, image).mean()):.4f}' for y in (x_in, *results.values()))
                print(f'| {percent} | {kind} {KINDS[kind]} | {"sharp" if sharp else "standard"} | {values} |')
    print(f'\nlargest PSNR loss against {names[1]} of any image, noise level, kind and head in dB: ' + ', '.join(f'{name} {value:.4f}' for name, value in loss.items()))


def reference(model, file: Path) -> dict:
    """Middle plane of the first image: direct reconstruction and its denoised image with the default settings of the app."""
    kdata = KData.from_file(file, KTrajectoryCartesian())
    image = DirectReconstruction(kdata)(kdata).data
    scale = image_scale(image)
    # DatasetKind of the checkpoint: complex T2-weighted, coilwise for a single coil
    kind = 2 + int(kdata.data.shape[-4] > 1)
    planes = image.reshape(-1, *image.shape[-2:]) / scale
    clean = torch.cat([denoise(model, batch, DEFAULT['noise_percent'] / 100, kind)[int(DEFAULT['sharp'])] for batch in planes.split(4)])
    clean = clean.reshape(image.shape) * scale
    middle = (0,) * (image.ndim - 4) + (slice(None), image.shape[-3] // 2)
    magnitude = lambda data: data[middle].abs().square().sum(0).sqrt().flatten().tolist()  # noqa: E731
    print(f'{file.name}: image {tuple(image.shape)}, scale {float(scale):.4e}, kind {kind}')
    return {'shape': list(image.shape), 'kind': kind, 'direct': magnitude(image), 'denoised': magnitude(clean)}


if __name__ == '__main__':
    parser = ArgumentParser(description='Check exported denoisers against PyTorch.')
    parser.add_argument('checkpoint')
    parser.add_argument('images', help='clean images (image, y, x) as .npy')
    parser.add_argument('files', nargs='+', help='exported files, the reference of the PSNR loss first')
    parser.add_argument('--measurements', nargs='*', default=[], type=Path, help='measurements of the end-to-end test')
    args = parser.parse_args()
    torch.manual_seed(0)
    with torch.no_grad():
        models = {'torch': load(args.checkpoint)} | {Path(file).stem: onnx_model(file) for file in args.files}
        clean = torch.from_numpy(np.load(args.images)).float()
        clean = clean / clean.flatten(1).quantile(0.99, dim=1)[:, None, None]
        agreement(models, clean)
        quality(models, clean)
        if args.measurements:
            references = {file.name: reference(models['torch'], file) for file in args.measurements}
            (FOLDER / '../e2e/denoiser.json').write_text(json.dumps(references))
