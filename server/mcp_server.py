"""igpu-forge MCP server.

Exposes image generation as MCP tools so any agent can call it natively without
knowing about ComfyUI or the CLI.

Two transports:

- **stdio** (default): the agent spawns this process. For local use.
- **http**: network server. Lets you dedicate one machine to generation (a ROG
  Ally X, an APU mini-PC) and consume it from agents running elsewhere - a
  Proxmox VM, a Mac, a laptop.

It manages the backend lifecycle: `generate_image` starts ComfyUI on demand and
`shutdown` frees GPU memory.

It does not depend on PyTorch - it only speaks HTTP to ComfyUI and manages
processes, so it runs in its own lightweight venv, independent of which backend
is installed. That venv is `server/.venv`, NOT a backend venv and NOT the system
Python: `mcp[cli]` is installed only there.

    PY=server/.venv/bin/python                 # Linux / macOS
    PY=server/.venv/Scripts/python.exe         # Windows

    $PY server/mcp_server.py                   # stdio
    $PY server/mcp_server.py --backend cuda    # pick the GPU
    $PY server/mcp_server.py --transport http  # network, port 8300

With more than one backend installed the GPU must be chosen explicitly, either
with --backend or through FORGE_BACKEND. Two instances on different ports can
drive both GPUs at once against the same shared `models/` folder.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Annotated, Literal

from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field

sys.path.insert(0, str(Path(__file__).resolve().parent))

import backends as bk  # noqa: E402
from workflows import (  # noqa: E402
    MODELS,
    build_multiref_workflow,
    build_reference_workflow,
    build_stitch_workflow,
    build_workflow,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="igpu-forge MCP server")
    ap.add_argument(
        "--backend", choices=sorted(bk.BACKENDS), default=None,
        help=(
            "GPU to drive. Defaults to FORGE_BACKEND, or to the single "
            "installed backend. Required when several are installed."
        ),
    )
    ap.add_argument(
        "--transport", choices=["stdio", "http", "sse"], default="stdio",
        help="stdio for local use; http to serve remote agents over the network",
    )
    ap.add_argument(
        "--host", default=os.environ.get("FORGE_MCP_HOST", "127.0.0.1"),
        help="bind address. 0.0.0.0 exposes it to the local network",
    )
    ap.add_argument(
        "--port", type=int, default=int(os.environ.get("FORGE_MCP_PORT", "8300")),
    )
    return ap.parse_args(argv)


# Parsed at import: the tool schema and the server instructions state what each
# model COSTS, and that depends on the GPU. Both are built before main() runs,
# so the backend has to be known by then. Importing the module (tests, tooling)
# takes the defaults instead of reading argv.
ARGS = _parse_args() if __name__ == "__main__" else _parse_args([])

# Name only - resolving the Backend here would hit the disk and abort the import
# when the choice is ambiguous. Resolution is deferred to _backend().
BACKEND_NAME = ARGS.backend or os.environ.get("FORGE_BACKEND")

# Which model to reach for when the caller does not say. It is a property of
# the silicon, not a preference: on RDNA3 the INT4 weights of krea2 run on
# native WMMA kernels and beat the 9B on both quality and time, while on a
# discrete GPU the 9B is affordable outright. Measured at 1024x1024 - see
# docs/BENCHMARKS.md.
_DEFAULTS = {
    "rdna3": (
        "draft",
        "On a Radeon 780M: draft ~75 s, krea2 ~128 s, final ~15 min. Default "
        "is 'draft' (Klein 4B) - a production model in its own right, and the "
        "only one that stays interactive on an iGPU while still taking "
        "references. 'krea2' is faster per unit of quality but accepts no "
        "references; 'final' is a 15-minute commitment.",
    ),
    "cuda": (
        "final",
        "On a discrete NVIDIA GPU the 9B is affordable: 'final' costs roughly "
        "4-5x 'draft' (46 s vs 10 s on an RTX 5070 Ti) and is the default. "
        "Use 'draft' only to iterate quickly.",
    ),
}
DEFAULT_MODEL, _COST_NOTE = _DEFAULTS.get(
    BACKEND_NAME,
    ("draft", "Cost grows draft < krea2 < final; call status() for the active backend."),
)

mcp = MCPServer(
    name="igpu-forge",
    instructions=(
        "Local image generation with FLUX.2 Klein. "
        f"{_COST_NOTE} "
        "The default is tuned for this GPU - do not override 'model' unless "
        "the user asks for a specific quality/speed trade-off. Note krea2 does "
        "NOT accept references: pass draft or final when using them. "
        "Prompts must be in English and "
        "phrased positively: the model runs at CFG 1.0 and has no negative "
        "prompt. Call shutdown() when done to free GPU memory."
    ),
    version="0.1.0",
)

PIDFILE_DIR = bk.RUN_DIR

_BACKEND: bk.Backend | None = None


def _backend() -> bk.Backend:
    """Resolve the backend once: --backend, then FORGE_BACKEND, then autodetect."""
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = bk.get(BACKEND_NAME)
    return _BACKEND


# The 9B takes ~15 min at 1024x1024 on a 780M, and ~29 at 1216x832. A generous
# ceiling avoids cutting off a legitimate render.
GEN_TIMEOUT = 3600.0


# --------------------------------------------------------------------------
# infrastructure
# --------------------------------------------------------------------------

def _get(url: str, timeout: float = 3.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def _post(url: str, payload: dict, timeout: float = 60.0):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _alive(b: bk.Backend) -> bool:
    try:
        _get(f"{b.url}/system_stats", timeout=2.0)
        return True
    except (urllib.error.URLError, OSError, TimeoutError):
        return False


def _ensure_up(b: bk.Backend, attention: str, timeout: float = 300.0) -> str:
    """Start the backend if it is not running. Returns a status note."""
    if _alive(b):
        return "already running"

    if not b.installed():
        raise RuntimeError(
            f"backend {b.name!r} is not installed at {b.venv}. "
            "Run the installer: python install.py"
        )

    flags = {
        "auto": [],
        "sdpa": ["--use-pytorch-cross-attention"],
        "split": ["--use-split-cross-attention"],
    }.get(attention, [])

    PIDFILE_DIR.mkdir(parents=True, exist_ok=True)
    log = PIDFILE_DIR / f"{b.name}.log"
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            b.launch_cmd(flags),
            cwd=str(b.comfy),
            env=b.launch_env(),
            stdout=fh,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
    (PIDFILE_DIR / f"{b.name}.pid").write_text(str(proc.pid), encoding="utf-8")

    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = log.read_text(encoding="utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"the backend died on startup:\n{tail}")
        if _alive(b):
            return f"started (pid {proc.pid}, attention={attention})"
        time.sleep(1.5)

    raise RuntimeError(f"timed out after {timeout}s waiting for startup")


def _run(b: bk.Backend, workflow: dict) -> dict:
    """Queue the workflow and wait. Returns output files and elapsed time."""
    started = time.time()
    prompt_id = _post(
        f"{b.url}/prompt", {"prompt": workflow, "client_id": str(uuid.uuid4())}
    )["prompt_id"]

    deadline = time.time() + GEN_TIMEOUT
    while time.time() < deadline:
        time.sleep(2.0)
        try:
            hist = _get(f"{b.url}/history/{prompt_id}", timeout=15.0)
        except Exception:  # noqa: BLE001
            continue
        if prompt_id not in hist:
            continue

        entry = hist[prompt_id]
        if entry.get("status", {}).get("status_str") == "error":
            raise RuntimeError(
                "generation failed: "
                + json.dumps(entry.get("status"), ensure_ascii=False)[:1500]
            )
        files = [
            str(bk.OUT / img["filename"])
            for out in entry.get("outputs", {}).values()
            for img in out.get("images", [])
        ]
        return {"images": files, "seconds": round(time.time() - started, 1)}

    raise RuntimeError(f"timed out after {GEN_TIMEOUT}s waiting for generation")


# --------------------------------------------------------------------------
# tools
# --------------------------------------------------------------------------

@mcp.tool()
def generate_image(
    prompt: Annotated[
        str,
        Field(description="Image description, in English. Describe what you DO want."),
    ],
    model: Annotated[
        Literal["draft", "krea2", "final"],
        Field(description=(
            "draft = Klein 4B, fastest. krea2 = Krea 2 Turbo INT4, 12.9B, no "
            f"references. final = Klein 9B, highest fidelity. {_COST_NOTE}"
        )),
    ] = DEFAULT_MODEL,
    width: Annotated[int, Field(description="Width in pixels, multiple of 16.", ge=256, le=2048)] = 1024,
    height: Annotated[int, Field(description="Height in pixels, multiple of 16.", ge=256, le=2048)] = 1024,
    steps: Annotated[int | None, Field(description="Sampling steps. Defaults: 4 for draft, 25 for final.")] = None,
    seed: Annotated[int | None, Field(description="Seed. Reusing it reproduces the same image.")] = None,
    references: Annotated[
        list[str] | None,
        Field(description="Files in the input/ directory used to keep subjects. See add_reference_image."),
    ] = None,
    stitch: Annotated[
        bool,
        Field(description="With 2+ references: stitch them into one image instead of chaining."),
    ] = False,
) -> dict:
    """Generate an image with FLUX.2 Klein on the local GPU.

    Starts the backend automatically if needed (a few seconds).

    Important usage notes:
    - Negative prompts DO NOT work here: the model runs at CFG 1.0, where
      the negative term cancels out. Always phrase things positively.
    - References carry the WHOLE subject, clothing included. To change an
      outfit, say so explicitly in the prompt.
    - 'draft' is a production model in its own right, not a preview of
      'final': they use different text encoders and produce different
      compositions from the same prompt.
    - 'krea2' gives the best quality/speed on an AMD iGPU because its INT4
      weights run on native WMMA kernels, but it does NOT support
      references. Create with krea2, then use draft/final to carry a
      subject across scenes.
    """
    b = _backend()
    refs = references or []
    if refs and model == "krea2":
        # krea2 has no reference path. Silently dropping the references would
        # return a plausible image of the wrong subject, which is worse than
        # failing: use 'final' for fidelity or 'draft' to iterate.
        raise ValueError(
            "krea2 does not support references. Call again with "
            "model='final' (best fidelity) or model='draft' (fast)."
        )
    # SDPA roughly doubles 4B throughput, but with the 9B it overflows 16 GB of
    # UMA and starts paging against system RAM. That trade-off is specific to
    # shared memory: on a discrete GPU ComfyUI already picks SDPA on its own,
    # and VRAM is not the binding constraint.
    attention = "sdpa" if (b.name == "rdna3" and model == "draft") else "auto"
    note = _ensure_up(b, attention=attention)

    common = dict(
        prompt=prompt, model=model, width=width, height=height,
        steps=steps, seed=seed,
    )
    if len(refs) > 1:
        builder = build_stitch_workflow if stitch else build_multiref_workflow
        wf = builder(references=refs, **common)
    elif refs:
        wf = build_reference_workflow(reference=refs[0], **common)
    else:
        wf = build_workflow(**common)

    result = _run(b, wf)
    result["backend"] = note
    result["model"] = model
    return result


@mcp.tool()
def add_reference_image(
    path: Annotated[str, Field(description="Absolute path to a local PNG/JPG file.")],
    name: Annotated[str, Field(description="Name to register it under, e.g. 'ana.png'.")],
) -> dict:
    """Register an image as a reusable subject reference.

    Once registered, pass its name in `references` of generate_image to keep
    that person or object across new scenes.

    Works best with front-facing, well-lit photos where the face is clear. A
    headshot against a plain background performs worse than a half-body shot
    in a real environment.
    """
    src = Path(path)
    if not src.is_file():
        raise RuntimeError(f"file not found: {path}")
    if not name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        name += ".png"

    input_dir = _backend().input_dir
    input_dir.mkdir(parents=True, exist_ok=True)
    dest = input_dir / name
    dest.write_bytes(src.read_bytes())
    return {"registered": name, "path": str(dest)}


@mcp.tool()
def list_reference_images() -> dict:
    """List the available reference images."""
    input_dir = _backend().input_dir
    if not input_dir.is_dir():
        return {"references": []}
    return {
        "references": sorted(
            p.name for p in input_dir.iterdir()
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        )
    }


@mcp.tool()
def status() -> dict:
    """Backend status: whether it is running and how much GPU memory is free."""
    b = _backend()
    info: dict = {
        "backend": b.name,
        "installed": b.installed(),
        "running": _alive(b),
        "url": b.url,
        "models": {
            name: {"steps": spec.steps, "unet": spec.unet}
            for name, spec in MODELS.items()
        },
    }
    if info["running"]:
        try:
            devices = _get(f"{b.url}/system_stats").get("devices", [])
            info["devices"] = [
                {
                    "name": d.get("name"),
                    "vram_free_gb": round(d.get("vram_free", 0) / 1024**3, 2),
                    "vram_total_gb": round(d.get("vram_total", 0) / 1024**3, 2),
                }
                for d in devices
            ]
        except Exception as exc:  # noqa: BLE001
            info["devices_error"] = str(exc)
    return info


@mcp.tool()
def shutdown() -> dict:
    """Stop the backend and free GPU memory.

    Worth calling after a batch of generations: the model stays resident
    and, on an APU, that memory is shared with the system.
    """
    b = _backend()
    pf = PIDFILE_DIR / f"{b.name}.pid"
    if not pf.exists():
        return {"stopped": False, "note": "no pidfile found; probably already stopped"}

    pid = pf.read_text(encoding="utf-8").strip()
    subprocess.run(["taskkill", "/PID", pid, "/T", "/F"], capture_output=True, check=False)
    pf.unlink(missing_ok=True)
    return {"stopped": True, "pid": pid}


def main() -> None:
    args = ARGS

    # Resolve now, not on the first tool call: an ambiguous or uninstalled
    # backend must fail where the operator can see it, not inside an agent's
    # tool result minutes later.
    b = _backend()
    print(f"[igpu-forge] backend: {b.name} ({b.label}), ComfyUI on port {b.port}",
          file=sys.stderr)

    if args.transport == "stdio":
        mcp.run("stdio")
        return

    remote = args.host not in ("127.0.0.1", "localhost", "::1")
    # On loopback we keep the SDK defaults: passing empty lists does NOT
    # mean "allow localhost", it means reject every Host. When binding
    # outside loopback it must be opened up, or the server returns 421 to
    # any remote client.
    security = (
        TransportSecuritySettings(
            enable_dns_rebinding_protection=False,
            allowed_hosts=["*"],
            allowed_origins=["*"],
        )
        if remote
        else None
    )

    if remote:
        print(
            f"[!] listening on {args.host}:{args.port} - reachable from the network.",
            file=sys.stderr,
        )
        print(
            "    There is no authentication: use it only on a trusted network,",
            file=sys.stderr,
        )
        print(
            "    behind a VPN (Tailscale/WireGuard) or a TLS proxy.",
            file=sys.stderr,
        )
    print(
        f"[igpu-forge] MCP listening on http://{args.host}:{args.port}/mcp",
        file=sys.stderr,
    )

    transport = "streamable-http" if args.transport == "http" else "sse"
    mcp.run(transport, host=args.host, port=args.port, transport_security=security)


if __name__ == "__main__":
    main()
