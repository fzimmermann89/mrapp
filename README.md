# MRapp

Run one MRI reconstruction in your browser with MR2, PyTorch and WebGPU or single-threaded Wasm. Use a recent Chromium browser. Gaussian splatting requires the Wasm CPU. Low rank requires a series of images. Measurements stay in the worker. The Python editor runs code with browser permissions, so only save code you trust.

Each file under [methods](methods) defines its name, docstring, dataclass settings and `run(kdata, params)` function. The shared fields and helpers are in [reconstruction.py](public/reconstruction.py). The `</>` button beside the method opens Monaco with Pyright. **Save locally** checks the method and rebuilds the form. It saves the source for that method on this browser origin. **Restore default** followed by **Save locally** removes the override.

The settings are available while Python starts. **Run reconstruction** queues a single run until the measurement is ready. **New from…** in the method menu copies the selected method, and **New from copy** uses the text currently in the editor. Set the Python `name` and save. Local methods are private to this browser profile and site. Clearing site data removes them.

The worker downloads optional packages such as Matplotlib when a method imports them. A method can declare `assets = ("modl-fastmri.f32",)` to load a file from the app on its first run.

**Export** saves the full complex result as MR2 HDF5, NumPy or NIfTI, or writes a DICOM series. Result filenames end in `_reconstruction` before the extension. The original measurement, optional noise and Pulseq inputs are available separately. To repeat a run, download **Python script** and the input files into one directory. Run `python reconstruct.py` with MRtwo and PyTorch installed. The script uses the settings and source from that run and writes `reconstruction.h5`. Custom Python code may require additional dependencies.

Use Node 24, Python 3 and curl. Run `npm ci` and `npm run dev`. For GitHub Pages run `npm run build` and serve `dist`. Set `CHROME` to a Chromium executable and run `npm test` after building.

The browser runtime in `public/torch` comes from [TorchJS](https://github.com/fzimmermann89/torchjs) at local revision 159afca with [MR2 next](https://github.com/fzimmermann89/mr2/tree/f33a75c70296aeeb6e31fa40252a78474d1354c4). The build fetches Pyodide packages using the pinned lockfile and verifies their checksums. The method structure and PDHG solvers follow [MRui](https://github.com/fzimmermann89/mrui). The [brain data](public/demo/README.md) and MoDL fastMRI weights come from the [TypeScript version](https://github.com/fzimmermann89/mrapp/tree/pure-ts). The residual CNN uses the PyTorch module with batch normalization folded into its convolution weights.
