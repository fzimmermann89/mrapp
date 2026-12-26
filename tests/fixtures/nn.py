"""Networks exported to ONNX (`nn/*.onnx`) and their outputs in PyTorch, and reconstructions that use a network.

Needs the packages `onnx` and `onnxscript` for the export.
"""

import sys
import warnings
from pathlib import Path

import onnx
import torch
from dump import dump
from torch.nn import functional

# fixture scripts next to this one must not shadow installed packages of the same name
sys.path = [path for path in sys.path if Path(path).resolve() != Path(__file__).resolve().parent]

import mr2  # noqa: E402
from mr2.algorithms.reconstruction import DirectReconstruction, PlugAndPlayReconstruction  # noqa: E402
from mr2.data import KData  # noqa: E402
from mr2.data.traj_calculators import KTrajectoryIsmrmrd  # noqa: E402
from mr2.nn import nets  # noqa: E402

warnings.filterwarnings('ignore')
torch.manual_seed(0)
FOLDER = Path(__file__).parent
(FOLDER / 'nn').mkdir(exist_ok=True)
values = {}


class Plain(torch.nn.Module):
    """A network without the keyword argument for conditioning, as the tracing of the export needs it."""

    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module
        self.eval()  # the export restores the mode of the exported module afterwards

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x)


class Zoo(torch.nn.Module):
    """Layers of convolutional networks that the networks of mr2.nn do not use."""

    def __init__(self, pad: bool = True):
        super().__init__()
        self.pad = pad
        self.down = torch.nn.Conv2d(2, 8, 3, stride=2, padding=1)
        self.depthwise = torch.nn.Conv2d(8, 8, 3, padding=2, dilation=2, groups=8, bias=False)
        self.grouped = torch.nn.Conv2d(8, 8, 1, groups=2)
        self.batch_norm = torch.nn.BatchNorm2d(8)
        self.batch_norm.running_mean.normal_()
        self.batch_norm.running_var.uniform_(0.5, 2)
        self.instance_norm = torch.nn.InstanceNorm2d(8, affine=True)
        self.instance_norm.weight.data.uniform_(0.5, 2)
        self.layer_norm = torch.nn.LayerNorm(8)
        self.prelu = torch.nn.PReLU(8)
        self.linear = torch.nn.Linear(8, 8)
        self.up = torch.nn.ConvTranspose2d(8, 4, 3, stride=2, padding=1, output_padding=1)
        self.head = torch.nn.Linear(2, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.down(functional.pad(x, (1, 1, 2, 0), mode='reflect') if self.pad else x)
        h = functional.leaky_relu(self.depthwise(h), 0.2)
        h = self.batch_norm(functional.max_pool2d(h, 3, stride=1, padding=1))
        h = functional.elu(self.grouped(h)) + functional.avg_pool2d(h, 3, stride=1, padding=1, count_include_pad=False)
        h = functional.gelu(self.prelu(self.instance_norm(h)), approximate='tanh')
        gate = functional.softplus(self.linear(self.layer_norm(h.permute(0, 2, 3, 1)))).permute(0, 3, 1, 2)
        h = h * torch.sigmoid(gate.mean(dim=(2, 3), keepdim=True))
        h = functional.hardswish(self.up(h))
        low, high = h.chunk(2, dim=1)
        coarse = functional.interpolate(functional.max_pool2d(h[:, :1], 2), scale_factor=2, mode='nearest')
        h = torch.cat([low.clamp(-0.5, 0.5), torch.tanh(high), coarse, h[:, 1:, ::2, ::2].repeat(1, 1, 2, 2)], dim=1)
        h = functional.pixel_shuffle(h, 2)
        h = functional.interpolate(h, size=(16, 16), mode='bicubic', align_corners=False)
        h = functional.interpolate(functional.avg_pool2d(h, 2), scale_factor=2, mode='bilinear', align_corners=True)
        h = torch.where(h > 0, torch.softmax(h, dim=1), functional.log_softmax(h, dim=1).exp().sqrt())
        pooled = self.head(functional.adaptive_avg_pool2d(h, 1).flatten(1))
        return x + torch.einsum('bc,bchw->bchw', pooled, h)


def export(name: str, module: torch.nn.Module, x: torch.Tensor, **options: object) -> None:
    """Write `nn/<name>.onnx` without the stack traces that the exporter stores with each node."""
    path = FOLDER / 'nn' / f'{name}.onnx'
    torch.onnx.export(module, (x,), path, input_names=['x'], output_names=['y'], external_data=False, **options)
    model = onnx.load(path)
    for node in model.graph.node:
        del node.metadata_props[:]
    del model.graph.value_info[:]
    onnx.save(model, path)
    print(f'wrote {path} ({path.stat().st_size / 1024:.0f} kB): {sorted({node.op_type for node in model.graph.node})}')


# networks of mr2.nn and other layers, compared on a random input
networks = {
    'cnn': nets.BasicCNN(2, 2, 2, n_features=(8, 8)),
    'unet': nets.UNet(2, 2, 2, attention_depths=(-1,), n_features=(4, 8), n_heads=2),
    'attention_gated_unet': nets.AttentionGatedUNet(2, 2, 2, n_features=(4, 8, 8)),
    'restormer': nets.Restormer(2, 2, 2, n_blocks=(1, 1), n_refinement_blocks=1, n_heads=(1, 2), n_channels_per_head=4),
    'zoo': Zoo(),
}
x = torch.randn(2, 2, 16, 16)
values['x'] = x
# onnxruntime only takes the sizes that a file declares: the network of the reconstructions runs at any size
dynamic = {'cnn': {'x': {0: torch.export.Dim('batch'), 2: torch.export.Dim('y'), 3: torch.export.Dim('x')}}}
with torch.no_grad():
    for name, network in networks.items():
        export(name, Plain(network), x, dynamo=True, dynamic_shapes=dynamic.get(name))
        values[name] = network(x)
    # the exporter and operator set of older versions of PyTorch, without the padding, whose widths it computes in the graph
    legacy = Zoo(pad=False)
    legacy.load_state_dict(networks['zoo'].state_dict())
    export('zoo_legacy', Plain(legacy), x, dynamo=False, opset_version=13)
    values['zoo_legacy'] = legacy(x)

    # any batch and image size
    unet = nets.UNet(2, 2, 2, attention_depths=(), n_features=(4, 8)).eval()
    size = {0: torch.export.Dim('batch'), 2: 2 * torch.export.Dim('half_y'), 3: 2 * torch.export.Dim('half_x')}
    export('unet_dynamic', Plain(unet), x, dynamo=True, dynamic_shapes={'x': size})
    values['x_other'] = torch.randn(1, 2, 12, 20)
    values.update(unet_dynamic=unet(x), unet_dynamic_other=unet(values['x_other']))

    # denoising, plug-and-play and unrolled reconstruction of the radial ISMRMRD file with the small CNN
    network = mr2.nn.ComplexAsChannel(networks['cnn'])

    def denoiser(image: torch.Tensor) -> torch.Tensor:
        """Residual network on images `(other, coils, z, y, x)` with a single slice."""
        return (image.squeeze(-3) + 0.1 * network(image.squeeze(-3))).unsqueeze(-3)

    kdata = KData.from_file(FOLDER / 'ismrmrd_radial.h5', KTrajectoryIsmrmrd())
    direct = DirectReconstruction(kdata)
    image = direct(kdata).data
    pnp = PlugAndPlayReconstruction(kdata, denoiser=denoiser, tau=1.0, max_iterations=5, cg_max_iterations=20)
    # the iterative reconstructions use the Pipe density compensation for the sensitivity maps and the first image
    start = DirectReconstruction(kdata, dcf='pipe')
    acquisition = start.fourier_op @ start.csm_op
    dc = mr2.nn.data_consistency.ConjugateGradientDC(0.5)
    (unrolled,) = acquisition.H(start.dcf_op(kdata.data)[0])
    for _ in range(3):
        unrolled = dc(denoiser(unrolled), kdata.data, acquisition)
    values.update(image=image, denoised=denoiser(image), pnp=pnp(kdata).data, modl=unrolled)

dump('nn', **values)
