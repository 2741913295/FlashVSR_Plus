"""Standalone elementwise kernels. The stream attention kernel is unchanged."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rope(X, C, S, Y, N: tl.constexpr, LEN: tl.constexpr, D: tl.constexpr,
          HEADS: tl.constexpr, SB: tl.constexpr, SH: tl.constexpr,
          ST: tl.constexpr, SD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    p = i % (D // 2)
    t = i // (D // 2) % LEN
    h = i // (D // 2 * LEN) % HEADS
    b = i // (D // 2 * LEN * HEADS)
    index = b * SB + h * SH + t * ST + 2 * p * SD
    a = tl.load(X + index, i < N, 0).to(tl.float64)
    z = tl.load(X + index + SD, i < N, 0).to(tl.float64)
    c = tl.load(C + t * (D // 2) + p, i < N, 0)
    s = tl.load(S + t * (D // 2) + p, i < N, 0)
    left, right = tl.inline_asm_elementwise(
        "{.reg .f64 a,b,c,d; mul.rn.f64 a,$2,$4; mul.rn.f64 b,$3,$5; "
        "mul.rn.f64 c,$3,$4; mul.rn.f64 d,$2,$5; sub.rn.f64 $0,a,b; add.rn.f64 $1,c,d;}",
        constraints="=d,=d,d,d,d,d", args=[a, z, c, s], dtype=(tl.float64, tl.float64),
        is_pure=True, pack=1)
    tl.store(Y + 2*i, left.to(tl.float32).to(tl.bfloat16), i < N)
    tl.store(Y + 2*i + 1, right.to(tl.float32).to(tl.bfloat16), i < N)


def rope(x, cos, sin):
    result = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    count = x.numel() // 2
    _rope[(triton.cdiv(count, 256),)](x, cos, sin, result, count, x.shape[2], x.shape[3],
                                    x.shape[1], *x.stride(), 256)
    return result


@triton.jit
def _rms(X, W, Y, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    x = tl.load(X + row * D + i, i < D, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    cast = (x * inv).to(tl.bfloat16).to(tl.float32)
    weight = tl.load(W + i, i < D, 0).to(tl.float32)
    tl.store(Y + row * D + i, cast * weight, i < D)


def rms(x, weight, eps):
    result = torch.empty_like(x)
    _rms[(x.numel() // x.shape[-1],)](x, weight, result, x.shape[-1], eps,
                                     triton.next_power_of_2(x.shape[-1]), enable_fp_fusion=False)
    return result


@triton.jit
def _wan_rmsnorm_kernel(
    X, G, Y, M,
    C: tl.constexpr,
    SCALE: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row_offsets = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_offsets = tl.arange(0, BLOCK_C)
    row_mask = row_offsets < M
    col_mask = col_offsets < C
    mask = row_mask[:, None] & col_mask[None, :]
    ptrs = row_offsets[:, None] * C + col_offsets[None, :]
    x = tl.load(X + ptrs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G + col_offsets, mask=col_mask, other=0.0).to(tl.float32)
    norm = tl.sqrt(tl.sum(x * x, axis=1))
    inv_norm = 1.0 / tl.maximum(norm, 1e-12)
    y = x * (inv_norm[:, None] * (SCALE * g[None, :]))
    if APPLY_SILU:
        y = y * tl.sigmoid(y)
    tl.store(Y + ptrs, y, mask=mask)


def wan_rmsnorm(x: torch.Tensor, gamma: torch.Tensor, scale: float, *, apply_silu: bool = False) -> torch.Tensor | None:
    """Fused WanRMSNorm (+ optional SiLU) for CUDA channels_last / channels_last_3d tensors."""
    if not x.is_cuda:
        return None
    if x.ndim == 5 and x.is_contiguous(memory_format=torch.channels_last_3d):
        x_last = x.permute(0, 2, 3, 4, 1)
        out = torch.empty_like(x)
        out_last = out.permute(0, 2, 3, 4, 1)
    elif x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last):
        x_last = x.permute(0, 2, 3, 1)
        out = torch.empty_like(x)
        out_last = out.permute(0, 2, 3, 1)
    else:
        return None
    c = x.shape[1]
    m = x.numel() // c
    if m == 0:
        return out
    block_c = triton.next_power_of_2(c)
    block_m = 8 if block_c <= 256 else 4
    gamma_1d = gamma.reshape(c).contiguous()
    grid = (triton.cdiv(m, block_m),)
    _wan_rmsnorm_kernel[grid](
        x_last, gamma_1d, out_last, m,
        C=c, SCALE=float(scale), APPLY_SILU=apply_silu,
        BLOCK_M=block_m, BLOCK_C=block_c,
    )
    return out
