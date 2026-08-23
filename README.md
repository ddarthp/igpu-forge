# igpu-forge

Local image generation on **AMD RDNA3 integrated GPUs**. Native ROCm — no ZLUDA,
no emulation, no patched Triton.

```bash
git clone https://github.com/ddarthp/igpu-forge
cd igpu-forge
python install.py
```

One command: detects your GPU, builds the environment, downloads 7.9 GB of models.

```bash
python server/imggen.py up
python server/imggen.py gen "a red fox in a snowy forest, golden hour"
```

**75 seconds**, 1024×1024, on an integrated GPU.

---

## What it's for

Turns a machine with an iGPU — a mini-PC, a **ROG Ally X**, a Ryzen laptop —
into an image generation server that **any AI agent can use over the network**.

- **Models:** FLUX.2 Klein 4B/9B, and **Krea 2 Turbo in native INT4**
- **Engine:** ComfyUI + PyTorch 2.10 / ROCm 7.14
- **Interfaces:** CLI and MCP server (stdio or HTTP)
- **Extra:** subject consistency across scenes via image reference

## Hardware

| | |
|---|---|
| **Tested on** | Radeon 780M (gfx1103) — Ryzen 7 8700G |
| **Should work on** | any `gfx110X`: 760M, 780M, **Z1 Extreme (ROG Ally X)**, RX 7000 series |
| **Also supports** | NVIDIA via `--backend cuda` |
| **Requirements** | Python 3.10–3.13, 16 GB RAM (16 GB UMA recommended on APUs), ~20 GB disk |

> **APU users:** set your UMA / VRAM allocation to 16 GB in BIOS. `Auto` often
> reports too little for ComfyUI to plan its memory correctly.

## The finding that makes this work

AMD's **official** ROCm support matrix for Windows does not list gfx1103. Every
guide for this GPU tells you to build ZLUDA on top of HIP SDK 5.7, with a
patched Triton and Visual Studio to compile it.

None of that is necessary. AMD's `gfx110X-all` nightly channel ships wheels with
**gfx1103 compiled natively**:

```bash
pip install --index-url https://rocm.nightlies.amd.com/v2/gfx110X-all/ \
    torch torchvision torchaudio
```

```
torch       : 2.10.0+rocm7.14
gcnArchName : gfx1103          <- native, no override
arch_list   : ['gfx1100','gfx1101','gfx1102','gfx1103']
```

**Official docs tell you what is supported, not what works.** The ground truth
was `torch.cuda.get_arch_list()` and a real matmul. Check it on your own machine:

```bash
python server/gpu_probe.py
```

Notably, **do not** set `HSA_OVERRIDE_GFX_VERSION=11.0.0` as most guides suggest.
gfx1103 is native here; the override would just mask the real target.

## Using it from an agent

### Local (stdio)

```bash
claude mcp add igpu-forge -- /path/to/repo/server/.venv/bin/python /path/to/repo/server/mcp_server.py
```

### Over the network

Dedicate one machine to generation and use it from wherever you work — a Proxmox
VM, a Mac, another laptop.

```bash
# on the machine with the iGPU
python server/mcp_server.py --transport http --host 0.0.0.0
```

```json
{ "mcpServers": { "igpu-forge": { "url": "http://192.168.1.50:8300/mcp" } } }
```

> ⚠️ **No authentication.** Anyone who can reach the port can generate images and
> shut down the service. Use it on a trusted network, behind a VPN (Tailscale,
> WireGuard) or a TLS proxy. **Never expose it to the internet.**

Tools: `generate_image`, `add_reference_image`, `list_reference_images`,
`status`, `shutdown`. `generate_image` starts ComfyUI on demand.

## Performance

1024×1024 on a Radeon 780M (12 CU, 16 GB UMA):

| Model | Params | Steps | Time | Format |
|---|---|---|---|---|
| Klein 4B | 4B | 4 | **75 s** cold · 48 s warm | GGUF Q8 |
| **Krea 2 Turbo** | **12.9B** | 8 | **~128 s** | **INT4 W4A4, native** |
| Klein 9B | 9B | 25 | 15.3 min | GGUF Q8 |

### Why a 12.9B model beats a 9B one

RDNA3 has WMMA units that multiply in **INT8 and INT4** directly. ComfyUI ships
`comfy_kitchen`, which carries a **HIP backend** with those kernels compiled:

```
Native ops:   asym_w4a8_int8, int8_tensorwise, convrot_w4a4
emulated ops: float8_e4m3fn, mxfp8, nvfp4, float8_e5m2
```

GGUF **dequantizes to fp16** before multiplying — it saves memory, not time.
INT4 W4A4 **multiplies in INT4** against the WMMA units, so it saves both. On
this GPU the INT4 kernels are up to **4.6× faster than fp16**, and the gap widens
with matrix size — the signature of real hardware acceleration rather than a
fallback path.

That is why `--with-krea2` is the recommended quality option on an iGPU, not
`--with-9b`.

> **Note for NVIDIA-oriented advice:** NVFP4 and MXFP8 are Blackwell formats.
> On RDNA3 they are *emulated* — they cost time instead of saving it. INT8 and
> INT4 are the formats that map to this silicon.

### Same code on a discrete GPU

`python install.py --backend cuda` adds a second backend that reuses the same
`models/` folder — no re-downloading:

| Model | Radeon 780M | RTX 5070 Ti |
|---|---|---|
| Klein 4B | 75 s | **10.2 s** |
| Krea 2 Turbo INT4 | 128 s | **36.3 s** |
| Klein 9B | 918 s | **46.3 s** |

See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for full numbers and why the
speedups are uneven.

## Three prompting rules that surprise people

These come from measurement, and they contradict what works in SDXL / SD 1.5:

1. **Negative prompts do nothing.** Klein is distilled and runs at CFG 1.0, where
   the negative term cancels out algebraically. Always describe what you *want*.
2. **Seeds do not preserve identity.** They fix initial noise, not faces. Use
   image references instead.
3. **References carry the whole subject**, clothing included. To change an
   outfit, say so explicitly.

Details in [`docs/USAGE.md`](docs/USAGE.md).

## Layout

```
install.py     one-command installer
backends/      one venv per GPU (created by the installer)
models/        weights, SHARED across backends
server/        CLI, MCP server, workflows, GPU probe
out/           generated images
```

ROCm and CUDA need mutually incompatible PyTorch builds, so they live in isolated
environments behind a small router. `models/` is shared: adding a second GPU means
populating a folder, not re-downloading tens of GB.

## Documentation

- [`docs/USAGE.md`](docs/USAGE.md) — CLI, MCP, prompting, troubleshooting
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — measured performance and tuning

## License

Code is MIT. **Models carry their own licenses:** FLUX.2 Klein 4B is Apache 2.0;
the 9B is open-weights, **non-commercial**. This repo ships no weights — the
installer downloads them from their original sources.
