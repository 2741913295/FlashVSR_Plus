"""Fixed-width packed layout construction without intermediate rank buffers."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(M, C, P, KEYS: tl.constexpr, QUERIES: tl.constexpr,
          NONEMPTY: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, WIDTH)
    keep = tl.load(M + row * KEYS + i, i < KEYS, False)
    if NONEMPTY:
        keep = keep | ((tl.sum(keep.to(tl.int32), 0) == 0) &
                       (i == tl.minimum(row % QUERIES, KEYS - 1)))
    keep_i = keep.to(tl.int32)
    count = tl.sum(keep_i, 0)
    rank = tl.cumsum(keep_i, 0) - 1
    tl.store(C + row, count)
    tl.store(P + row * KEYS + rank, i, keep)
    tl.store(P + row * KEYS + i, KEYS, (i >= count) & (i < KEYS))


def packed(mask, nonempty):
    b, h, q, k = mask.shape
    counts = torch.empty((b*h, q), device=mask.device, dtype=torch.int32)
    indices = torch.empty((b*h, q, k), device=mask.device, dtype=torch.int32)
    _pack[(b*h*q,)](mask.contiguous(), counts, indices, k, q, nonempty,
                   triton.next_power_of_2(k), num_warps=8)
    return counts, indices
