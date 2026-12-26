# `score-qmri.onnx`

The built-in denoiser: a UNet with 28 million parameters for complex MR images.

- Inputs: `x` float32 `(batch, 2, height, width)` with real and imaginary part as channels and sizes that are
  multiples of 16, `sigma` float32 (noise level), `kind` int32 (kind of image).
- Outputs: `y` and `y_sharp`, float32 in the shape of `x`.
- Weights are stored as float16 and computed in float32.

Export and check against PyTorch:

    python models/export_denoiser.py <checkpoint>
    python models/check_denoiser.py <checkpoint> <images.npy> public/models/score-qmri.onnx

# `modl-fastmri.onnx`

The network of the built-in MoDL: a residual CNN with 0.4 million parameters, trained by `examples/scripts/modl.py` of
MRtwo on T1-weighted fastMRI brain scans with 12-fold random Cartesian undersampling.

- Input: `x` float32 `(batch, 2, height, width)` with real and imaginary part as channels, any size, of the image of
  k-space data with unit standard deviation.
- Output: `y`, float32 in the shape of `x`.
- The 8 iterations share it. Their regularization weights are in `src/networks/modlFastmri.ts`.

Export, which prints the weights:

    python models/export_modl.py <checkpoint>
