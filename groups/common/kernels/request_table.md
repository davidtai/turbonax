# `request_table.qkh.hpp`

The table that a launch for many requests reads. Host twin: `groups/common/request_table.zig`.

## Overview

A step packs the rows of all requests behind each other. The caches lie in pools with one slice per *place*. The table says which rows and which place belong to a request.

| Buffer | Type / Shape | Written by | Content |
|---|---|---|---|
| table | `uint [>= requests, 4]` | host | One `Request` per request, 16 bytes |
| `acc_lens` | `int [>= requests]` | host or GPU | Accepted rows of each request. 0 or less commits nothing |
| `path` | `int [all rows]` | host or GPU | Entry `row0 + j` is the row of accepted token `j`, counted from `row0` |

`Request` is `{ place, row0, rows, pos }`, four `uint`:

| Field | Meaning |
|---|---|
| `place` | Slice of every pool that belongs to the request |
| `row0` | First row of the request in the packed step tensors |
| `rows` | Rows of the request in this step, 1 to 16 |
| `pos` | Tokens of the request before this step |

## Helpers (`namespace tnx_requests`)

| Function | Result |
|---|---|
| `load_request(table, req)` | Line `req` of the table |
| `line_of_row(table, n, row)` | The request of packed step row `row`, for launches with one threadgroup per row. `n` when the row lies behind all requests; a row between two requests gives the later one, so the caller checks `row0` |
| `accepted(acc_lens, req, rows)` | Accepted rows, at least 0 and at most `rows` |
| `path_row(path, r, j)` | Row of accepted token `j`. An entry outside the request gives its first row |

`acc_lens` and `path` can come from the GPU, so no host check sees them. The last two functions keep every read inside the rows of the request, and with the host check every write inside its place.

## Host check

`request_table.check` refuses the launch when a request does not fit the step tensors or its place, when two requests have the same place or share a step row, when the requests are not in the order of their rows, or when there are more than 256 requests, 256 places or 16 rows in one request.

## Verification

- `request_table: a request must fit its limits and own its place` in `groups/common/request_table.zig` (host).
- `gpu-qsa-requests-attention-parity`: a broken `line_of_row` that gives a row to the request before it.
- `gpu-qsa-requests-parity`: negative and too large `acc_lens`, `path` entries outside the request, and broken kernels that ignore either.
