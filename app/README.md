# MRapp

The browser app. Everything runs in a Web Worker; there is no server.

    npm install
    npm run dev       # development server
    npm run build     # production build in dist/
    npm run e2e       # end-to-end test of dist/ in headless Chromium

## Adding a reconstruction

1. Add a file in `src/algorithms/` that exports `algorithm({ id, name, description, fields, run })`.
   `run(kdata, params, context)` returns an `IData`. `sense.ts` is a short example.
2. Start `fields` with `...imageFields` from `shared.ts` for the settings all methods share.
3. Add it to `imageAlgorithms` in `src/algorithms/index.ts`.

The form is generated from the fields.

## Adding a network

1. Export it to ONNX into `public/models/` and allow the file in `.gitignore`.
2. Add a file in `src/networks/` that exports `network({ id, name, description, role, file, megabytes, fields, build })`.
   `build(model, params)` returns the network for one plane `(1, 2, y, x)`. `modlFastmri.ts` is a short example.
3. Add it to `networks` in `src/networks/index.ts`.

A setting of type `network` with the same `role` then offers it, as `denoiser` in `src/algorithms/pnp.ts`.

## Structure

- `src/algorithms/`: one file per reconstruction method.
- `src/networks/`: one file per built-in network.
- `src/worker/`: the worker that reads files, reconstructs and serves slices. `protocol.ts` lists its messages.
- `src/components/`: the interface, taken from [MRui](https://github.com/fzimmermann89/mrui).
- `public/models/`: the files of the built-in networks.

## Hosting

`dist/` is a static site that runs under any path. Threads on the CPU need cross-origin isolation:

    Cross-Origin-Opener-Policy: same-origin
    Cross-Origin-Embedder-Policy: require-corp

On hosts that cannot send these headers, such as GitHub Pages, the service worker `isolation.js` adds them.
