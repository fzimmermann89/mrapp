const unsupported = new Error("This zip archive cannot be read here. Extract the file and select it on this device.");

/** The response with the bytes `start` to `end` of `url`, or with its last `-start` bytes. */
async function range(url: string, signal: AbortSignal, start: number, end?: number) {
  const response = await fetch(url, { credentials: "omit", redirect: "error", signal, headers: { Range: `bytes=${start}${end === undefined ? "" : `-${end - 1}`}` } });
  if (response.status !== 206) throw new Error();
  return response;
}
const view = async (response: Response) => new DataView(await response.arrayBuffer());

/** The file `member` of the zip archive at `url`, of which only the directory and that file are downloaded. */
async function unzip(url: string, member: string, signal: AbortSignal) {
  // the archive ends with a record that locates its directory, which lists the files with their place
  const tail = await view(await range(url, signal, -65557));
  let end = tail.byteLength - 22;
  while (tail.getUint32(end, true) !== 0x06054b50) end--;
  const [length, first] = [tail.getUint32(end + 12, true), tail.getUint32(end + 16, true)];
  // archives and files of more than 4 GB have their sizes elsewhere
  if (first === 0xffffffff) throw unsupported;
  const directory = await view(await range(url, signal, first, first + length));
  const text = new TextDecoder();
  for (let entry = 0; entry < directory.byteLength; ) {
    const [nameLength, extraLength, commentLength] = [28, 30, 32].map((at) => directory.getUint16(entry + at, true));
    if (text.decode(new Uint8Array(directory.buffer, entry + 46, nameLength)) === member) {
      const [method, size, offset] = [directory.getUint16(entry + 10, true), directory.getUint32(entry + 20, true), directory.getUint32(entry + 42, true)];
      if (Math.max(size, offset) === 0xffffffff || (method !== 0 && method !== 8)) throw unsupported;
      const header = await view(await range(url, signal, offset, offset + 30));
      const start = offset + 30 + header.getUint16(26, true) + header.getUint16(28, true);
      const packed = await range(url, signal, start, start + size);
      if (method === 0) return packed.blob();
      return new Response(packed.body!.pipeThrough(new DecompressionStream("deflate-raw"))).blob();
    }
    entry += 46 + nameLength + extraLength + commentLength;
  }
  throw new Error();
}

/**
 * The measurement behind a link to a file of a public Zenodo record. A file inside a zip archive of the record is
 * given after `#`, as in `https://zenodo.org/records/1/files/data.zip#folder/scan.h5`.
 */
export async function downloadZenodoFile(link: string, signal: AbortSignal): Promise<File> {
  const match = /^https:\/\/zenodo\.org\/records\/(\d+)\/files\/([^/?#]+?)(?:\?download=1)?(?:#(.+))?$/.exec(link.trim());
  const invalid = new Error("Use a public Zenodo file link ending in .h5, .ismrmrd, .mr2, .mrd or .dat.");
  if (!match) throw invalid;

  let archive: string, member: string | undefined;
  try {
    [archive, member] = [match[2], match[3]].map((part) => part && decodeURIComponent(part));
  } catch {
    throw invalid;
  }
  const name = (member ?? archive).split("/").at(-1)!;
  if (!/^[^\\\p{Cc}]+\.(h5|ismrmrd|mr2|mrd|dat)$/iu.test(name) || (member !== undefined && !/\.zip$/i.test(archive))) throw invalid;

  // Zenodo's file API allows cross-origin downloads from the browser.
  const url = `https://zenodo.org/api/records/${match[1]}/files/${encodeURIComponent(archive)}/content`;
  try {
    if (member !== undefined) return new File([await unzip(url, member, signal)], name);
    const response = await fetch(url, { credentials: "omit", redirect: "error", signal });
    if (!response.ok) throw new Error();
    return new File([await response.blob()], name);
  } catch (error) {
    if (error === unsupported) throw error;
    throw new Error("Could not download this file from Zenodo. Check the link or upload it manually.");
  }
}

/**
 * The measurement that the app serves to try the reconstructions on: a T2-weighted brain slice at 0.6 T with 14 coils,
 * every second line and 24 calibration lines, which `demo.py` makes from the IBT data of the A4IM project (CC BY 4.0).
 */
export const demo = {
  label: "Brain at 0.6 T, 2× undersampled (3 MB)",
  source: "IBT data for A4IM project, zenodo.org/records/18847561, CC BY 4.0",
  load: async (signal: AbortSignal) => {
    const response = await fetch("demo/brain.h5", { signal });
    if (!response.ok) throw new Error("Could not download the demo data.");
    return new File([await response.blob()], "brain.h5");
  },
};
