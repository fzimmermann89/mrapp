# MRapp

MR image reconstruction in the browser, on the GPU (WebGPU) or the CPU (WebAssembly). Files are read in the page and
nothing is uploaded.

**Try it: https://fzimmermann89.github.io/mrapp/**

- Reads ISMRMRD, Siemens Twix and MR2 files, also from Zenodo links, and comes with a demo scan.
- Direct, SENSE, GRAPPA, TV, TGV, wavelet, low rank, Gaussian splat, plug-and-play, MoDL and quantitative
  reconstructions.
- Built-in denoiser and MoDL network, or your own ONNX networks.
- Viewer for images and k-space, DICOM export.

The app is in [`app`](app). It runs on `mr2`, a TypeScript port of [MRtwo](https://github.com/fzimmermann89/mr2), in
`src`.

## Library

```ts
import * as mr2 from 'mr2'

await mr2.init() // { backend: 'cpu' } for WebAssembly
const kdata = await mr2.data.KData.fromFile(file, new mr2.data.KTrajectoryIsmrmrd())
const sense = await mr2.algorithms.reconstruction.RegularizedIterativeSENSEReconstruction.create({ kdata })
const image = await sense.forward(kdata)
const dicom = await image.toDicom()
```

It follows the Python package: same classes, names in camelCase, keyword arguments as one options object.
What differs:

- Tensors are `float32`, `complex64`, `int32` or `bool`.
- No operator overloading: `a @ b` is `a.matmul(b)` for tensors and `A.compose(B)` for operators, `a + b` is `a.add(b)`.
- Only reading values is asynchronous: `await x.data()`. Algorithms that check convergence are `async`.
- Memory is freed by `tidy(() => ...)` or `x.dispose()`.
- Objects that read values during setup are made with `await X.create(...)`.
- Networks are ONNX files: `await mr2.nn.OnnxModel.load(file)`. There is no training.

Under Node, install `webgpu` for the GPU backend and optionally `onnxruntime-node`.

## Development

    npm install
    npm test                      # WebGPU
    MR2_BACKEND=cpu npm test      # WebAssembly
    npm run build:kernels         # after changing a kernel

| Folder | Content |
| --- | --- |
| `src/tensor` | Tensors, FFT, linear algebra, autograd |
| `src/backend` | WebGPU and WebAssembly backends |
| `src/operators` | Operators, functionals and signal models |
| `src/algorithms` | Optimizers and reconstructions |
| `src/data` | Data containers and file reading |
| `src/nn` | ONNX networks and data consistency |
| `tests` | Tests against reference values of the Python package |
