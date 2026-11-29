# Safetensors

Memory-mapped reader for binary `.safetensors` weight archives.

## Ownership and layering

- **Layer:** shared model-file parsing (next to `gguf.qs`).
- **Depends on:** standard library `fileview` and `jsondocument`, plus
  `quantization.qs` (`numberformats`) for half/single/bfloat16 decoding.
- **Owns:** header size and JSON validation, tensor dtype/shape/offset indexing,
  read-only mapped access (`FileView`), and floating-point decoding of small
  tensors.

## Public API (`safetensors`)

| Member | Meaning |
| --- | --- |
| `openSafeTensors(filePath)` | Memory-maps and validates a `.safetensors` archive. |
| `SafeTensorsFile.tensorCount()` | Number of tensors indexed in the archive. |
| `SafeTensorsFile.tensorAt(index)` | Metadata (`TensorEntry`: name, dtype, shape, dataOffset, byteLength, elementCount). |
| `SafeTensorsFile.hasTensor(name)` | Whether a tensor with `name` exists. |
| `SafeTensorsFile.requireTensor(name)` | Returns the `TensorEntry` or throws `ArgumentException`. |
| `SafeTensorsFile.fileView()` | Underlying read-only `FileView` for zero-copy streaming. |
| `SafeTensorsFile.readFloat64(name)` | Decodes an F32/F16/BF16 tensor into `float64[]`. |
| `SafeTensorsFile.close()` | Releases the file mapping. |
