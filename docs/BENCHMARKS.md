# Benchmarks

All numbers measured on this hardware, with a fixed seed:

| | |
|---|---|
| CPU | AMD Ryzen 7 8700G (Phoenix) |
| GPU | Radeon 780M — gfx1103, 12 CU, RDNA3 |
| Memory | 2× 32 GB DDR5, running at 5200 MT/s |
| UMA | 16 GB allocated in BIOS |
| Bandwidth | ~83 GB/s — **the actual bottleneck** |
| Stack | PyTorch 2.10 + ROCm 7.14, ComfyUI, GGUF Q8_0 |

## Text-to-image, 1024×1024

| Model | Params | Steps | s/iter | Total | Format |
|---|---|---|---|---|---|
| Klein 4B | 4B | 4 | 9.9 (sdpa) · 18.5 (auto) | **75 s** cold · 48 s warm | GGUF Q8 |
| **Krea 2 Turbo** | **12.9B** | 8 | ~14 | **~128 s** | **INT4 W4A4** |
| Klein 9B | 9B | 25 | 34.5 | 918 s (15.3 min) | GGUF Q8 |

Cold vs warm is ~28 s of loading weights from disk.

### Why the 12.9B model beats the 9B one by 7×

Because of the *format*, not the size.

GGUF dequantizes to fp16 before every matmul: it saves memory, not time. INT4
W4A4 multiplies directly against RDNA3's WMMA units. ComfyUI's bundled
`comfy_kitchen` carries a HIP backend with those kernels compiled, and reports
exactly what is real and what is faked:

```
Native ops:   asym_w4a8_int8, int8_tensorwise, convrot_w4a4
emulated ops: float8_e4m3fn, mxfp8, nvfp4, float8_e5m2
```

Measured kernel throughput on gfx1103 (mean of 20 iterations):

| shape (M×K×N) | fp16 | int8 | int4 W4A4 | int4 speedup |
|---|---|---|---|---|
| 1024×3072×3072 | 4.87 ms | 3.74 ms | 2.58 ms | 1.89× |
| 4096×3072×3072 | 17.49 ms | 9.69 ms | 4.81 ms | 3.64× |
| 4096×3072×12288 | 70.46 ms | 33.96 ms | 15.36 ms | **4.59×** |

The speedup **grows with matrix size**. A dequantization fallback would stay
flat or degrade; that curve is the signature of real hardware acceleration.

**NVFP4 and MXFP8 are Blackwell formats and are emulated here** — on RDNA3 they
cost time instead of saving it. INT8 and INT4 are the formats that map to this
silicon. Advice written for NVIDIA hardware does not transfer.

### Cross-backend comparison

Same prompt, same seed, same weights — only the GPU changes:

| Model | Params | Radeon 780M (iGPU) | RTX 5070 Ti | Speedup |
|---|---|---|---|---|
| Klein 4B | 4B | 75 s | **10.2 s** | 7.4x |
| Krea 2 Turbo INT4 | 12.9B | 128 s | **36.3 s** | 3.5x |
| Klein 9B | 9B | 918 s | **46.3 s** | **19.8x** |

Klein 9B at 1.05 s/iter on the 5070 Ti versus 34.5 s/iter on the 780M.

### The speedups are deliberately uneven

Krea 2 gains only 3.5x while Klein 9B gains 20x, and that is the whole point of
this document:

> On the 780M, Krea 2 was already running on **native INT4 kernels** — close to
> what that hardware can do. Klein 9B in GGUF was **emulated**, wasting the GPU.

Moving to a faster card helps most whichever model was worst matched to the
previous hardware. Krea 2 was near its relative ceiling; Klein 9B started from
the floor.

**Corollary: pick the format for the silicon.** RDNA3 has INT8/INT4 WMMA units,
so `convrot_w4a4` wins there. Blackwell bet on FP4 instead, so **NVFP4** is the
format to use on an RTX 50 — the very one that is emulated and slow on RDNA3.
There is no universally best quantization.

## Krea 2 limitation

Krea 2 is **text-to-image only** in this stack. It is not a FLUX architecture,
so `ReferenceLatent` does not apply — passing a reference fails with a tensor
mismatch. Its `Krea2StyleReferenceNode` targets style and feeds a cloud API
node, not the local model.

Use Krea 2 to create, and the Klein profiles to carry a subject across scenes.

### Resolution does not scale linearly

At 1216×832 — slightly *fewer* pixels than 1024² — the 9B jumps from 34.5 s/iter
to **70.4 s/iter (~29 min per image)**. Attention cost grows faster than pixel
count, and memory pressure compounds it.

**The 9B is not practical on this iGPU.** It exists in the installer for people
running a discrete GPU.

## Attention backend

The optimum depends on model size, not on the GPU:

| Model | auto (sub-quadratic) | sdpa | Memory with sdpa |
|---|---|---|---|
| Klein 4B | 18.5 s/it | **9.9 s/it** (~2×) | contained |
| Klein 9B | 34.5 s/it | 31.2 s/it (~10%) | **38.4 GiB — thrashing** |

With the 9B, SDPA exceeds the 16 GB of dedicated UMA and starts paging against
system RAM: it gains 10% in compute and loses it all in memory. Progress stalled
for over a minute mid-run.

**SDPA does not change output** — same seed and prompt produce an identical
image. It only trades speed against memory. That makes it a safe lever.

The MCP server picks automatically: `sdpa` for `draft`, `auto` for `final`.

## Reference-based generation

| Mode | Time (4B) |
|---|---|
| Plain text-to-image | 75 s |
| One reference | 104.6 s |
| Two references, 1216×832 | 213.5 s |
| Two references, stitched | 122.8 s |

References add a `VAEEncode` pass plus extra conditioning.

## Model sizing

Cost scales with `parameters × steps`:

| Model | Params | Steps | Relative work |
|---|---|---|---|
| Klein 4B | 4B | 4 | 16 |
| SDXL | 2.6B | 25 | 65 |
| Klein 9B | 9B | 25 | **225** |

The 9B is ~14× the work of the 4B, not 2×, because it is **not distilled** — it
needs 20–30 steps where the 4B needs 4.

## A note on estimates

Initial projections for the 9B were **optimistic by ~2.5×** (3–6 min predicted,
15.3 min actual). They were derived by scaling a published *FLUX 12B @1024² =
~60 s on Radeon 8060S* figure by CU count and memory bandwidth, assuming a ~3.5×
factor. The real gap between those two iGPUs is considerably larger.

**Don't extrapolate between iGPU generations. Measure.**

## Disk footprint

| Component | Size |
|---|---|
| `flux-2-klein-4b-Q8_0.gguf` | 4.01 GB |
| `qwen_3_4b_fp4_flux2.safetensors` | 3.58 GB |
| `flux2-vae.safetensors` | 0.31 GB |
| **Base install** | **7.9 GB** |
| `flux-2-klein-9b-Q8_0.gguf` | 9.29 GB |
| `qwen_3_8b_fp8mixed.safetensors` | 8.07 GB |
| **With `--with-9b`** | **25.3 GB** |

Plus ~6.5 GB for the backend virtualenv.

Note that each Klein variant uses **its own text encoder** — they share only the
VAE. The 4B and 9B therefore produce different compositions from the same prompt
and seed, which is why the 4B is not a preview of the 9B.

## Room left on the table

- **EXPO / XMP.** These numbers were taken with RAM at 5200 MT/s despite 5600
  SPD. That is ~8% of bandwidth in the exact resource that limits an iGPU.
- **`--reserve-vram`** could bound SDPA's memory use and make it viable on the 9B.
- **Fewer steps.** The 9B at 15 steps instead of 25 is untested against quality.
