// The library is written against the types of Node, where a view of a shared buffer is a valid WebAssembly binary
// (`src/backend/cpu/queue.ts`). The types of the browser only take views of an `ArrayBuffer`.
declare namespace WebAssembly {
  function compile(bytes: Uint8Array): Promise<Module>;
}
