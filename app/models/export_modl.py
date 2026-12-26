"""Export the network of the MoDL example of MRtwo to ONNX for the built-in MoDL of the app.

Usage: python export_modl.py <checkpoint of examples/scripts/modl.py> [file, default ../public/models/modl-fastmri.onnx]

Needs `torch`, `mr2`, `onnx` and `onnxscript`. Writes the residual CNN that all iterations share,

    x  float32 (batch, 2, height, width)  real and imaginary part of the image
    y  float32 (batch, 2, height, width)  regularization image

and prints the learned regularization weight of each iteration. The network expects the image of k-space data with
unit standard deviation.
"""

import sys
from pathlib import Path

import torch
from mr2.nn.nets import BasicCNN


class Network(torch.nn.Module):
    """The residual CNN of the checkpoint on real and imaginary part as channels."""

    def __init__(self, state: dict) -> None:
        super().__init__()
        prefix = 'network._orig_mod.module.module.module.'
        weights = {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)}
        features = [value.shape[0] for key, value in weights.items() if key.endswith('weight') and value.ndim == 4][:-1]
        self.cnn = BasicCNN(n_dim=2, n_channels_in=2, n_channels_out=2, n_features=features, norm='batch')
        self.cnn.load_state_dict(weights)
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the network to `x (batch, 2, height, width)`."""
        return x + self.cnn(x)


def load(checkpoint: str | Path) -> tuple[Network, list[float]]:
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)['modl']
    weights = state['log_regularization_weights'].exp() if 'log_regularization_weights' in state else state['regularization_weights']
    return Network(state), weights.tolist()


if __name__ == '__main__':
    path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent.parent / 'public/models/modl-fastmri.onnx'
    network, weights = load(sys.argv[1])
    dim = torch.export.Dim
    torch.onnx.export(
        network,
        (torch.randn(2, 2, 32, 48),),
        path,
        input_names=['x'],
        output_names=['y'],
        dynamic_shapes={'x': {0: dim('batch'), 2: dim('height'), 3: dim('width')}},
        dynamo=True,
        external_data=False,
    )
    print(f'{path}: {path.stat().st_size} bytes, regularization weights {[round(weight, 4) for weight in weights]}')
