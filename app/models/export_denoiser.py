"""Export the score-qmri denoiser to ONNX for the built-in denoiser of the app.

Usage: python export_denoiser.py <EMA checkpoint of run 829982> [file, default ../public/models/score-qmri.onnx]
           [--weights fp16|fp32]

Needs `torch`, `mr2` (0.261213), `onnx` and `onnxscript`. The network always computes in float32. By default the file
stores the weights of the convolutions and linear layers, which are all but 0.2 % of the parameters, as float16
(57 MB) with a `Cast` to float32, which onnxruntime evaluates once when it loads the file. `--weights fp32` stores
them as they are (114 MB).

One graph computes the EDM prediction of both heads of the network:

    x        float32 (batch, 2, height, width)  real and imaginary part, height and width multiples of 16
    sigma    float32 ()                         noise level per real channel in the units of x
    kind     int32 ()                           index of the image kind, 0 to 13
    y        float32 (batch, 2, height, width)  main head
    y_sharp  float32 (batch, 2, height, width)  auxiliary head, trained with SSIM and L1
"""

from argparse import ArgumentParser
from math import log
from pathlib import Path

import numpy as np
import onnx
import torch
from mr2.nn.nets import UNet

STRIDE = 16


class Denoiser(torch.nn.Module):
    """The EDM prediction D(x, sigma, kind) of the checkpoint, with the layout of its state dict."""

    def __init__(self, checkpoint: dict) -> None:
        super().__init__()
        spec = checkpoint['cli_config']['model']
        dim = spec['diffusion']['cond_dim']
        self.sigma_data = spec['diffusion']['sigma_data']
        self.unet = UNet(**spec['unet']['init_args'])
        self.cond_mlp = torch.nn.ModuleDict(
            {
                'kind_embed': torch.nn.Embedding(spec['diffusion']['num_kinds'], dim // 2),
                'mlp': torch.nn.Sequential(torch.nn.Linear(dim, dim), torch.nn.SiLU(), torch.nn.Linear(dim, dim)),
            }
        )
        self.register_buffer('freq', torch.exp(torch.arange(dim // 4) * (-log(10000) / (dim // 4 - 1))), persistent=False)
        self.load_state_dict(checkpoint['ema']['shadow'])
        self.eval()

    def forward(self, x: torch.Tensor, sigma: torch.Tensor, kind: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Denoise `x (batch, 2, height, width)` with both heads."""
        angle = sigma.log() / 4 * self.freq
        cond = self.cond_mlp['mlp'](torch.cat((angle.sin(), angle.cos(), self.cond_mlp['kind_embed'](kind))))
        denom = sigma.square() + self.sigma_data**2
        raw = self.unet(x * denom.rsqrt(), cond=cond.expand(x.shape[0], -1))
        clean = self.sigma_data**2 / denom * torch.cat((x, x), 1) + sigma * self.sigma_data / denom.sqrt() * raw
        return clean.chunk(2, dim=1)


def load(checkpoint: str | Path) -> Denoiser:
    return Denoiser(torch.load(checkpoint, map_location='cpu', weights_only=True))


def half(model: onnx.ModelProto) -> None:
    """Store the weights of convolutions and linear layers as float16, cast to float32 where the graph reads them."""
    consumers = {name: node for node in model.graph.node for name in node.input}
    casts = []
    for weight in model.graph.initializer:
        node, name = consumers.get(weight.name), weight.name
        if node is None or node.op_type not in ('Conv', 'Gemm', 'MatMul') or len(weight.dims) < 2:
            continue
        weight.CopyFrom(onnx.numpy_helper.from_array(onnx.numpy_helper.to_array(weight).astype(np.float16), f'{name}_fp16'))
        casts.append(onnx.helper.make_node('Cast', [weight.name], [name], to=onnx.TensorProto.FLOAT))
    nodes = [*casts, *model.graph.node]
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def export(denoiser: Denoiser, path: Path, weights: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dim = torch.export.Dim
    torch.onnx.export(
        denoiser,
        (torch.randn(2, 2, 2 * STRIDE, 3 * STRIDE), torch.tensor(0.05), torch.tensor(2, dtype=torch.int32)),
        path,
        input_names=['x', 'sigma', 'kind'],
        output_names=['y', 'y_sharp'],
        dynamic_shapes={'x': {0: dim('batch'), 2: STRIDE * dim('height'), 3: STRIDE * dim('width')}, 'sigma': None, 'kind': None},
        dynamo=True,
        external_data=False,
    )
    model = onnx.load(path)
    # the exporter stores a stack trace with each node and the exported program, whose symbols differ between runs
    for node in model.graph.node:
        del node.metadata_props[:]
    del model.graph.metadata_props[:]
    del model.graph.value_info[:]
    if weights == 'fp16':
        half(model)
    onnx.save(model, path)
    print(f'wrote {path} ({path.stat().st_size / 1e6:.1f} MB, weights as {weights})')


if __name__ == '__main__':
    parser = ArgumentParser(description='Export the score-qmri denoiser to ONNX.')
    parser.add_argument('checkpoint', help='EMA checkpoint of run 829982')
    parser.add_argument('file', nargs='?', type=Path, default=Path(__file__).parent / '../public/models/score-qmri.onnx')
    parser.add_argument('--weights', choices=('fp16', 'fp32'), default='fp16', help='how the weights are stored')
    args = parser.parse_args()
    with torch.no_grad():
        export(load(args.checkpoint), args.file, args.weights)
