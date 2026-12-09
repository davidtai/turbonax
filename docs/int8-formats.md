# Int8 GEMM formats (moved)

The specification of the int8 GEMM formats `HINT8` and `HINT8-RF` is now in [formats/hint8.md](formats/hint8.md).
The specification did not change when it moved. The new page has a new title and header, and one sentence changed
because the code contradicted it. This page stays at its old
path so that existing links still work. [README.md](README.md) is the index of all formats and kernels.

Each section of the old page has the same heading in the new page, so you can follow an old link with this table.

| Old section | New location |
|---|---|
| Summary | [formats/hint8.md#summary](formats/hint8.md#summary) |
| Names and short names | [formats/hint8.md#names](formats/hint8.md#names) |
| Numerics | [formats/hint8.md#numerics](formats/hint8.md#numerics) |
| Rotation (`H<h>`) | [formats/hint8.md#rotation-hh](formats/hint8.md#rotation-hh) |
| Quantization (`F`) | [formats/hint8.md#quantization-f](formats/hint8.md#quantization-f) |
| Accumulation and fold | [formats/hint8.md#accumulation-and-fold](formats/hint8.md#accumulation-and-fold) |
| Kernels with their own layout or order | [formats/hint8.md#kernels-with-their-own-layout-or-order](formats/hint8.md#kernels-with-their-own-layout-or-order) |
| Retrofit sources | [formats/hint8.md#retrofit-sources](formats/hint8.md#retrofit-sources) |
| The `hint8-rf` pack | [formats/hint8.md#the-hint8-rf-pack](formats/hint8.md#the-hint8-rf-pack) |
| Conformance notes for existing consumers | [formats/hint8.md#conformance-notes-for-existing-consumers](formats/hint8.md#conformance-notes-for-existing-consumers) |
