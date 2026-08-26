# Usage

Two ways to drive the same engine: **by hand** (CLI) and **from an agent** (MCP).

---

## Install

```bash
python install.py               # auto-detects GPU, downloads 7.9 GB (Klein 4B)
python install.py --with-krea2  # Krea 2 Turbo INT4: 12.9B in ~128 s (+11 GB)
python install.py --with-9b     # Klein 9B: high quality, ~15 min/image (+18 GB)
python install.py --backend rdna3   # force a backend
python install.py --models-only     # only download weights
```

The installer is idempotent — re-run it and it picks up whatever is missing.
Downloads resume if interrupted.

It will:

1. Create a virtualenv under `backends/<name>/`
2. Install PyTorch from the right index (ROCm nightly for AMD, cu128 for NVIDIA)
3. Clone ComfyUI and the ComfyUI-GGUF custom node
4. Install ComfyUI's dependencies, working around a pip resolver trap (see below)
5. Verify the GPU actually executes work
6. Download model weights into the shared `models/` folder

### APU note

If you're on an APU (8700G, Z1 Extreme, 7840U...), set the **UMA / VRAM
allocation to 16 GB in BIOS**. On `Auto`, the reported VRAM is often too small
for ComfyUI to plan memory correctly.

---

## By hand — CLI

All commands run with the backend's Python, from the repo root:

```bash
PY=backends/rdna3/bin/python               # Linux / macOS
$PY = "backends\rdna3\Scripts\python.exe"  # Windows
```

### Lifecycle

```bash
$PY server/imggen.py up                    # start (seconds)
$PY server/imggen.py up --attention sdpa   # ~2x faster with the 4B
$PY server/imggen.py status                # alive? how much VRAM free?
$PY server/imggen.py down                  # stop and release GPU memory
```

**Always shut down when you're done.** The model stays resident and, on an APU,
that memory is shared with the system.

### Generate

```bash
# fast — Klein 4B, ~75 s (48 s once the model is loaded)
$PY server/imggen.py gen "a red fox in a snowy forest, golden hour"

# best quality/speed on an iGPU — Krea 2 Turbo INT4, 12.9B in ~128 s
$PY server/imggen.py gen "a red fox in a snowy forest" -m krea2

# maximum quality — Klein 9B, ~15 min at 1024x1024
$PY server/imggen.py gen "a red fox in a snowy forest" -m final

# size, steps, seed
$PY server/imggen.py gen "..." -W 1216 -H 832 -s 15 --seed 42

# name the output files instead of the default profile prefix
$PY server/imggen.py gen "..." --prefix fox_study -b 4
```

Images land in `out/`. Width and height must be multiples of 16.
`--prefix` sets the filename stem, which is what makes scripted batches
(a series of variations, a training set) land as an ordered, greppable group
instead of a pile of `klein_draft_000NN_`.

### Keeping a subject across scenes

```bash
cp photo.png backends/rdna3/ComfyUI/input/ana.png

$PY server/imggen.py gen "the same woman on a beach at sunset" --ref ana.png

# two subjects in one scene
$PY server/imggen.py gen "the two of them at a cafe" --ref ana.png --ref juan.png
$PY server/imggen.py gen "..." --ref ana.png --ref juan.png --stitch
```

> Reference images only work on the **Klein** profiles (`draft`, `final`).
> Krea 2 is not a FLUX architecture, so `ReferenceLatent` does not apply to it —
> the CLI refuses the combination up front instead of failing mid-generation.
> Create with Krea 2, then carry the subject across scenes with Klein.

`--stitch` merges the references into a single side-by-side image instead of
chaining them. Chaining lets the first reference dominate; stitching gives both
subjects equal weight. Try both.

From the MCP server, `add_reference_image` handles the copy for you.

### Diagnostics

```bash
$PY server/imggen.py probe    # GPU, architecture, real matmul
$PY server/imggen.py check    # validate workflows against the live server
```

`check` compares every workflow against the server's `/object_info`: node types,
input names, and whether the model files are actually visible. If something is
misconfigured, it tells you exactly what instead of failing with an opaque 400.

---

## From an agent — MCP

The MCP server exposes the same functionality as native tools. The agent doesn't
need to know ComfyUI is involved.

It runs in its own lightweight venv (`server/.venv`) and **does not depend on
PyTorch** — it only speaks HTTP to ComfyUI and manages processes.

That venv is the one to run it with. `mcp[cli]` is installed **only** there —
not in the backend venvs, not in the system Python:

```bash
PY=server/.venv/bin/python                 # Linux / macOS
$PY = "server\.venv\Scripts\python.exe"  # Windows
```

The CLI (`imggen.py`) is stdlib-only and runs under any Python 3.10+; the MCP
server is the one with a dependency.

### Picking the GPU

With a single backend installed there is nothing to choose. With **both**, the
server refuses to guess and needs `--backend` (or `FORGE_BACKEND`); it resolves
this at startup, so a wrong value fails in the terminal rather than inside an
agent's tool result.

```bash
$PY server/mcp_server.py --backend cuda
```

The choice also changes what the agent is *told* — and what it reaches for:

| Backend | Default `model` | Why |
|---|---|---|
| `cuda` | `final` — Klein 9B | ~46 s on an RTX 5070 Ti. The quality model is affordable outright. |
| `rdna3` | `draft` — Klein 4B | ~75 s. The only one that stays interactive on an iGPU *and* takes references. |

Both the default and the cost of every model go into the tool schema per
backend, and the instructions tell the agent not to override `model` unless the
user asks for a specific trade-off.

`krea2` is never a default. It is the best quality-per-second on RDNA3, but it
accepts **no references** — and `generate_image` now rejects that combination
with an error instead of silently dropping them and returning a plausible image
of the wrong subject.

Two instances on different ports can drive both GPUs at once against the same
shared `models/` folder:

```bash
$PY server/mcp_server.py --backend rdna3 --transport http --port 8300
$PY server/mcp_server.py --backend cuda  --transport http --port 8301
```

### Local — stdio

The agent spawns the process. Use this when agent and GPU share a machine.

```bash
claude mcp add igpu-forge -- /path/to/repo/server/.venv/bin/python /path/to/repo/server/mcp_server.py --backend cuda
```

```json
{
  "mcpServers": {
    "igpu-forge": {
      "command": "/path/to/repo/server/.venv/bin/python",
      "args": ["/path/to/repo/server/mcp_server.py", "--backend", "cuda"]
    }
  }
}
```

> On Windows the interpreter lives in `server\.venv\Scripts\python.exe`,
> not `bin/python`.

### Over the network — HTTP

Dedicate a machine to generation and consume it from elsewhere: an agent in a
Proxmox VM, on a Mac, or on a laptop, with the GPU in a mini-PC or a ROG Ally X.

On the machine with the GPU:

```bash
$PY server/mcp_server.py --backend cuda --transport http --host 0.0.0.0
```

On the client:

```json
{
  "mcpServers": {
    "igpu-forge": { "url": "http://192.168.1.50:8300/mcp" }
  }
}
```

> ⚠️ **There is no authentication.** Anyone who can reach the port can generate
> images and shut down the service. Use it on a trusted network only, behind a
> VPN (Tailscale, WireGuard) or a TLS-terminating proxy with auth.
> **Never expose it directly to the internet.**

### Tools

| Tool | What it does |
|---|---|
| `generate_image` | Generates. **Starts the backend on demand.** |
| `add_reference_image` | Registers a local photo as a subject reference. |
| `list_reference_images` | Lists available references. |
| `status` | Active backend, models, free VRAM. |
| `shutdown` | Stops the backend and frees GPU memory. |

`generate_image` accepts `prompt`, `model` (`draft`/`krea2`/`final`), `width`,
`height`, `steps`, `seed`, `references` (list) and `stitch`. `krea2` does not
accept references.

### Without MCP — any agent with a shell

The CLI is already an agent interface:

```bash
backends/rdna3/bin/python server/imggen.py gen "a prompt" -m draft
```

Manual control and agent usage are **the same mechanism**, not two.

### Environment variables

| Variable | Purpose |
|---|---|
| `FORGE_BACKEND` | Force a backend when several are installed (`--backend` wins) |
| `FORGE_HOST` | ComfyUI bind address (default `127.0.0.1`) |
| `FORGE_MCP_HOST` | MCP bind address |
| `FORGE_MCP_PORT` | MCP port (default `8300`) |

---

## Prompting rules that are not optional

These come from measurement, not assumption, and they differ from what works in
SDXL / SD 1.5.

### 1. Negative prompts do nothing

Klein is a distilled model that runs at **CFG 1.0**. At that value:

```
pred = uncond + cfg × (cond − uncond)
cfg = 1  →  pred = cond
```

The negative term **cancels out algebraically**. Passing `-n` only costs an extra
text encoding pass with zero effect. **Always describe what you want.**

### 2. Seeds do not preserve identity

A seed fixes the initial noise, not a face. Change the prompt and you get a
different person. To keep a subject, use references.

### 3. References carry the entire subject

Clothing included. In testing, a person appeared in a different city still
wearing the same sweater, unprompted. To change an outfit, **say so explicitly
and positively**.

> The common principle: **with these models you state what you want, never what
> you don't.**

### Photorealism

These models drift toward clean stock-photo composition. If you want something
that reads as a real phone photo, imperfection has to be requested:

```
shot on iPhone, slight motion blur, uneven lighting, imperfect framing,
26mm wide lens distortion
```

---

## Troubleshooting

### `no backend installed`

Run `python install.py`. If GPU detection fails, force it:
`python install.py --backend rdna3`.

### `torch.cuda.is_available()` is False on AMD

Run `python server/gpu_probe.py`. Check that `arch_list` includes your `gfx`
target. If your GPU isn't `gfx110X`, this project's ROCm index won't cover it —
look for the matching channel at `https://rocm.nightlies.amd.com/v2/`.

Do **not** set `HSA_OVERRIDE_GFX_VERSION` if your architecture appears natively
in `arch_list`; it only masks the real target.

### pip hangs for a long time during install

ComfyUI's `requirements.txt` declares `torch`. Installing it directly would drag
the CUDA build from PyPI and overwrite your ROCm one. Worse, pinning a version
that doesn't exist on PyPI (like `2.10.0+rocm7.14`) sends pip's resolver into
endless backtracking.

The installer already handles this: it filters `torch*`, `kornia` and `spandrel`
out of the requirements and installs them separately with `--no-deps`. If you
install by hand, do the same.

### Out of memory with the 9B model

Start with the default attention (`up` with no `--attention`). SDPA is ~2× faster
on the 4B but overflows 16 GB of UMA on the 9B and starts paging against system
RAM — it ends up slower and can starve the OS.

Other options: lower the resolution, drop steps to 15, or use a smaller
quantization (Q6_K instead of Q8_0).

### Python 3.14

Not supported. ComfyUI and the ROCm wheels don't cover it yet. Use 3.10–3.13.

### Faces of real people don't look like them

Expected. Image references approximate a physical type; they are not a face
identity system. The right tool is a **LoRA** trained on 15–20 photos, which
adjusts model weights instead of hinting at a face.

Also: a headshot against a plain background is a poor reference — the model has
to invent the entire body and pulls the face toward an average. A half-body shot
in a real environment works better.
