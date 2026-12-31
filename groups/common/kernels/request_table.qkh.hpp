// SPDX-License-Identifier: Apache-2.0
// The table that a launch for many requests reads: one line per request. Host twin: `groups/common/request_table.zig`.

#ifndef TURBONAX_REQUEST_TABLE_QKH_HPP
#define TURBONAX_REQUEST_TABLE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>

namespace tnx_requests {

struct Request {
    uint place; // slice of every pool that belongs to the request
    uint row0;  // first row of the request in the packed step tensors
    uint rows;  // rows of the request in this step
    uint pos;   // tokens of the request before this step
};
static_assert(sizeof(Request) == 16u, "Request must match request_table.Request");

static inline __attribute__((always_inline)) Request load_request(const device uint* table, uint req) {
    return reinterpret_cast<const device Request*>(table)[req];
}

// First request whose rows end after packed step row `row`, or `n`. The requests lie in the order of their rows, so
// `row` belongs to that request unless it lies before `row0`.
static inline __attribute__((always_inline)) uint line_of_row(const device uint* table, uint n, uint row) {
    uint lo = 0u;
    uint hi = n;
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1;
        const Request r = load_request(table, mid);
        if (row >= r.row0 + r.rows) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

// Accepted rows of the request, at most `rows`. The GPU may have written the count; 0 or less commits nothing.
static inline __attribute__((always_inline)) uint accepted(const device int* acc_lens, uint req, uint rows) {
    const int acc = acc_lens[req];
    if (acc <= 0) return 0u;
    return (uint(acc) < rows) ? uint(acc) : rows;
}

// Row of accepted token `j`, counted from `row0`. An entry outside the request falls back to its first row.
static inline __attribute__((always_inline)) uint path_row(const device int* path, thread const Request& r, uint j) {
    const uint node = uint(path[r.row0 + j]);
    return (node < r.rows) ? node : 0u;
}

} // namespace tnx_requests
#endif

#endif // TURBONAX_REQUEST_TABLE_QKH_HPP
