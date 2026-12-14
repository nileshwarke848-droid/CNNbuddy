export const MAX_GGUF_BYTES = 8 * 1024 * 1024 * 1024

export interface GgufHeader {
  version: number
  tensors: number
  metadataItems: number
}

/** Early UI feedback only; the local backend repeats these checks before import. */
export function inspectGgufHeader(bytes: Uint8Array, sizeBytes: number): GgufHeader {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < 24) {
    throw new Error('This file is too short to be a supported GGUF model.')
  }
  if (String.fromCharCode(...bytes.slice(0, 4)) !== 'GGUF') {
    throw new Error('This is not a GGUF model file (the required GGUF header is missing).')
  }
  if (!Number.isSafeInteger(sizeBytes) || sizeBytes < 24 || sizeBytes > MAX_GGUF_BYTES) {
    throw new Error('GGUF files must be between 24 bytes and 8 GiB for this bounded local import.')
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const version = view.getUint32(4, true)
  const tensorsBig = view.getBigUint64(8, true)
  const metadataBig = view.getBigUint64(16, true)
  if (version !== 2 && version !== 3) {
    throw new Error(`GGUF version ${version} is unsupported here. CNNbuddy accepts GGUF version 2 or 3.`)
  }
  if (tensorsBig < 1n || tensorsBig > 10_000_000n || metadataBig < 1n || metadataBig > 100_000n) {
    throw new Error('The GGUF header has an empty or out-of-range tensor/metadata count.')
  }
  return { version, tensors: Number(tensorsBig), metadataItems: Number(metadataBig) }
}

export async function inspectGgufFile(file: File): Promise<GgufHeader> {
  const bytes = new Uint8Array(await file.slice(0, 24).arrayBuffer())
  return inspectGgufHeader(bytes, file.size)
}
