from __future__ import annotations

from inference.config import InferenceConfig


def spatial_blocks_for_dimensions(height: int, width: int) -> int:
    """Return the number of 128x128 spatial attention blocks."""
    return (height // 128) * (width // 128)


def adaptive_base_offload_layer_count(spatial_blocks: int, total_layers: int = 30) -> int:
    """Choose how many KV-cache layers to offload for 30-layer base/v1 on 24GB VRAM.

    All resolutions with offload > 0 uniformly use bounded 2-slot KVStaging:
      - <=120 blocks (<=1080p): offload 0  -> full GPU residency
      - <=225 blocks (1440p):   offload 14 -> keep 16 on GPU
      - <=260 blocks (2K):      offload 20 -> keep 10 on GPU (<20 GiB VRAM, ~1.2 GiB Shared)
      - <=310 blocks (~3K):     offload 26 -> keep 4 on GPU
      - <=360 blocks (~3.2K):   offload 28 -> keep 2 on GPU
      - >360 blocks (4K, 510): offload 30 -> full offload to avoid WDDM paging
    """
    if spatial_blocks <= 120:
        offload = 0
    elif spatial_blocks <= 225:
        offload = 14
    elif spatial_blocks <= 260:
        offload = 20
    elif spatial_blocks <= 310:
        offload = 26
    elif spatial_blocks <= 360:
        offload = 28
    else:
        offload = total_layers
    return min(offload, total_layers)


def apply_adaptive_memory_policy(
    config: InferenceConfig,
    *,
    height: int,
    width: int,
    explicit_decode_every: bool = False,
    explicit_cache_offload: bool = False,
) -> dict[str, int | bool]:
    """Configure resolution-adaptive decode_every, FFN chunking, and KV offload."""
    blocks = spatial_blocks_for_dimensions(height, width)

    ffn_chunk = 32768 if blocks <= 360 or getattr(config, "fast_math", False) else 16384
    config.stream_ffn_chunk_tokens = ffn_chunk

    if not explicit_decode_every:
        config.decoder.decode_every = 32 if config.decoder.kind == "vae" else 16

    offload_count = len(config.stream_cache_offload_layers)
    if not explicit_cache_offload and not config.is_hybrid_sliding:
        offload_count = adaptive_base_offload_layer_count(blocks)
        config.stream_cache_offload_layers = tuple(range(offload_count))
        config.stream_cache_offload_mode = "auto" if offload_count > 0 else "never"
        config.stream_cache_pin_memory = False
        config.bounded_kv_staging = offload_count > 0

    return {
        "spatial_blocks": blocks,
        "decode_every": (
            int(config.decoder.decode_every)
            if isinstance(config.decoder.decode_every, int)
            else 0
        ),
        "offload_layers": offload_count,
        "ffn_chunk_tokens": ffn_chunk,
        "pin_memory": bool(config.stream_cache_pin_memory),
        "bounded_kv_staging": bool(config.bounded_kv_staging),
    }
