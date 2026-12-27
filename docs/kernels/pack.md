# The hint8-rf pack and the retrofit converters

[Kernel catalog](README.md) · [HINT8 format](../formats/hint8.md) · [Example](#worked-example) · [Checks](#how-we-know-it-is-right) · [Entry points](#entry-points)

## What problem it solves

Many models ship already quantized, in NVFP4, MXFP8 or MLX's 8-bit affine format. To run them on the int8 kernels,
a consumer must turn each weight into `I8-H<h>-RF` codes and row scales. Doing this at every load costs time, and a
pack written to disk must hold exactly the bits a load would make. These modules convert such weights on the GPU and
write and read the `hint8-rf` pack, a model release whose converted tensors are stored as `I8-H<h>-RF`.

## How it works

The converters read a packed source row, rebuild its f32 values by the formulas of
[HINT8, "Retrofit sources"](../formats/hint8.md#retrofit-sources), multiply by the splitmix64 signs, run the radix-2
Hadamard transform, and quantize with the `F` rule, all in one pass with no dequantized copy in device memory.
`encodeConvertBank` takes an expert bank [E, N, K] in NVFP4, MXFP8 or 8-bit affine, one SIMD group per row. `encodeConvertLinear`
takes a linear [N, K] in 8-bit affine or MXFP8 and writes `I8-H<h>-RF` or the HINT8 block format. The source values
are exact in f32 for NVFP4 and MXFP8, and need one rounding for 8-bit affine with 16-bit scales. So the converters'
codes and scales equal the host reference `tests/ref/retrofit.zig` `reference` bit for bit.

The pack modules are MLX-free. `pack.rf` is the reader: it parses the `hint8_quant` marker in `config.json`, gives the
h of each tensor by the longest name suffix that matches at a `.` boundary, and decides from dtypes and shapes alone
whether a tensor is converted. `pack.writer` writes a pack: the caller converts each tensor and names the source
tensors it replaces, and the writer copies every other tensor byte for byte, writes the index, and writes
`config.json` last, so that a pack is whole only when that file exists. The writer never replaces or removes a file,
and it refuses an output folder inside the source or one that already holds a pack. A consumer calls the same
converters when it loads a source release and when it writes a pack, so the two give the same bits.

[HINT8, "The `hint8-rf` pack"](../formats/hint8.md#the-hint8-rf-pack) is the normative definition of the marker, the
tensor rule and the files.

### Worked example

Converting a bank with E = 4, N = 128 and K = 512 yields `[4,128,512]` signed bytes and `[4,128]` float scales. Check the scale for the same output row in two experts with different ranges. This detects accidental sharing across experts.

## Operands and shapes

The table gives the form of a converted tensor and the sources that the converters read.

| Item | Form |
|---|---|
| Converted tensor | `<base>.weight` I8 [N, K] or [E, N, K]; `<base>.scales` F32 [N] or [E, N]; no other sibling |
| h | 256 or 64 in a pack; `convertLinear` can also write other h for load-time use |
| K | h divides K. The reader takes K up to 133,144; `convertBank` and the GEMMs take K up to 65,536, and `convertLinear` checks no K bound of its own. |
| Sources | NVFP4 (e2m1 codes, e4m3 scales per 16), MXFP8 (e4m3 bytes, ue8m0 scales per 32), 8-bit affine (16-bit scale and bias per group) |

## Integer math

The converters use the signed Hadamard rotation and the `F` quantizer with correctly rounded division
([integer-math.md](../integer-math.md) sections 2 and 3). The exact f32 source values make the conversion
reproducible.

## How we know it is right

| Test | What it checks |
|---|---|
| `zig build gpu-hint8-convert-parity` (`tests/gpu_hint8_convert_gate.zig`) | `encodeConvertBank` on NVFP4, MXFP8 and 8-bit affine banks at h 256 and 64, and `encodeConvertLinear` on 8-bit affine and MXFP8 linears, match `tests/ref/retrofit.zig` and the frozen v1 shaders bit for bit; a bank against the wrong h fails; the refusals. |
| `zig build test` (`turbonax-pack-test`, `groups/quant/src/pack/`) | The reader's refusals; a small source written as a pack and read back; the `I8-H256-RF` and `I8-H64-RF` test vectors and their digest against the retrofit reference. |

No test in the repository runs the converters on a real model layer; a consumer can check one real layer against `tests/ref/retrofit.zig` (`reference`).

## Entry points

| Function | Location |
|---|---|
| `hint8_convert.encodeConvertBank` | [`groups/quant/src/hint8_convert.zig`](../../groups/quant/src/hint8_convert.zig) |
| `hint8_convert.encodeConvertLinear`, `.linearFormat` | [`groups/quant/src/hint8_convert.zig`](../../groups/quant/src/hint8_convert.zig) |
| `pack.rf.parse`, `.check` | [`groups/quant/src/pack/rf.zig`](../../groups/quant/src/pack/rf.zig) |
| `pack.writer.Writer.init`, `.replaceLinear`, `.addShard`, `.finish` | [`groups/quant/src/pack/writer.zig`](../../groups/quant/src/pack/writer.zig) |
| `retrofit.reference` | [`tests/ref/retrofit.zig`](../../tests/ref/retrofit.zig) |
