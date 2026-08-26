"""imggen - local image generation CLI.

One mechanism for both humans and agents: agents call the same subcommands
through a shell.

    python server/imggen.py up                      # start the backend
    python server/imggen.py status                  # is it alive?
    python server/imggen.py gen "an astronaut cat"
    python server/imggen.py down                    # stop it

    --backend rdna3|cuda    pick a GPU (default: the installed one)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import backends as bk  # noqa: E402

PIDFILE_DIR = bk.ROOT / "server" / ".run"

# Attention backends. The optimum depends on model size - see the measured
# table in backends.py. `auto` lets ComfyUI decide (it picks sub-quadratic).
ATTENTION = {
    "auto": [],
    "subquad": ["--use-quad-cross-attention"],
    "split": ["--use-split-cross-attention"],
    "sdpa": ["--use-pytorch-cross-attention"],
}


# --------------------------------------------------------------------------
# HTTP helpers
# --------------------------------------------------------------------------

def _get(url: str, timeout: float = 3.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def _post(url: str, payload: dict, timeout: float = 30.0):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def is_alive(b: bk.Backend) -> bool:
    try:
        _get(f"{b.url}/system_stats", timeout=2.0)
        return True
    except (urllib.error.URLError, OSError, TimeoutError):
        return False


def pidfile(b: bk.Backend) -> Path:
    return PIDFILE_DIR / f"{b.name}.pid"


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

def cmd_up(b: bk.Backend, args) -> int:
    if is_alive(b):
        print(f"[already up] {b.name} at {b.url}")
        return 0

    if not b.installed():
        print(f"[FAIL] backend {b.name!r} is not installed at {b.venv}")
        return 1

    PIDFILE_DIR.mkdir(parents=True, exist_ok=True)
    log = PIDFILE_DIR / f"{b.name}.log"

    print(f"[up] starting {b.name} -> {b.url} (attention: {args.attention})")
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            b.launch_cmd(ATTENTION[args.attention]),
            cwd=str(b.comfy),
            env=b.launch_env(),
            stdout=fh,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
    pidfile(b).write_text(str(proc.pid), encoding="utf-8")

    deadline = time.time() + args.timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"[FAIL] the process died. Log: {log}")
            print(log.read_text(encoding="utf-8", errors="replace")[-2000:])
            return 1
        if is_alive(b):
            print(f"[OK] {b.name} ready at {b.url} (pid {proc.pid})")
            return 0
        time.sleep(1.5)

    print(f"[FAIL] timed out after {args.timeout}s. Log: {log}")
    return 1


def cmd_down(b: bk.Backend, args) -> int:
    pf = pidfile(b)
    if not pf.exists():
        print(f"[down] no pidfile for {b.name}; already stopped?")
        return 0

    pid = pf.read_text(encoding="utf-8").strip()
    subprocess.run(
        ["taskkill", "/PID", pid, "/T", "/F"],
        capture_output=True,
        check=False,
    )
    pf.unlink(missing_ok=True)
    print(f"[down] {b.name} stopped (pid {pid})")
    return 0


def cmd_status(b: bk.Backend, args) -> int:
    alive = is_alive(b)
    print(f"backend   : {b.name}")
    print(f"url       : {b.url}")
    print(f"installed : {b.installed()}")
    print(f"running   : {alive}")
    if alive:
        try:
            stats = _get(f"{b.url}/system_stats")
            for dev in stats.get("devices", []):
                free = dev.get("vram_free", 0) / 1024**3
                total = dev.get("vram_total", 0) / 1024**3
                print(f"device    : {dev.get('name')}")
                print(f"vram      : {free:.2f} / {total:.2f} GiB free")
        except Exception as exc:  # noqa: BLE001
            print(f"(could not read stats: {exc})")
    return 0 if alive else 1


def cmd_probe(b: bk.Backend, args) -> int:
    return subprocess.call([str(b.python), str(bk.ROOT / "server" / "gpu_probe.py")])


def cmd_check(b: bk.Backend, args) -> int:
    """Diff every workflow against /object_info: nodes, inputs and files."""
    if not is_alive(b):
        print(f"[FAIL] {b.name} is not running. Run: imggen.py up --backend {b.name}")
        return 1

    from workflows import (  # noqa: PLC0415
        MODELS,
        build_workflow,
        check_choices,
        validate_against_server,
    )

    info = _get(f"{b.url}/object_info", timeout=60.0)
    print(f"[check] {len(info)} tipos de nodo registrados en el server\n")

    failed = False
    for name in MODELS:
        wf = build_workflow(prompt="test", model=name)
        problems = validate_against_server(wf, info) + check_choices(wf, info)
        if problems:
            failed = True
            print(f"[FAIL] profile {name!r}:")
            for pb in problems:
                print(f"   - {pb}")
        else:
            print(f"[OK] profile {name!r}: graph and files are valid")
        print()

    return 1 if failed else 0


def cmd_gen(b: bk.Backend, args) -> int:
    if not is_alive(b):
        print(f"[FAIL] {b.name} is not running. Run: imggen.py up --backend {b.name}")
        return 1

    from workflows import (  # deferred import
        MODELS,
        build_multiref_workflow,
        build_reference_workflow,
        build_stitch_workflow,
        build_workflow,
    )

    spec = MODELS[args.model]
    steps = spec.steps if args.steps is None else args.steps
    cfg = spec.cfg if args.cfg is None else args.cfg

    builder = build_workflow
    extra_kwargs = {}
    if len(args.ref) > 1:
        builder = build_stitch_workflow if args.stitch else build_multiref_workflow
        extra_kwargs['references'] = args.ref
    elif args.ref:
        builder = build_reference_workflow
        extra_kwargs['reference'] = args.ref[0]

    wf = builder(
        prompt=args.prompt,
        negative=args.negative,
        model=args.model,
        width=args.width,
        height=args.height,
        steps=steps,
        cfg=cfg,
        seed=args.seed,
        batch=args.batch,
        prefix=args.prefix,
        **extra_kwargs,
    )

    client_id = str(uuid.uuid4())
    started = time.time()
    resp = _post(f"{b.url}/prompt", {"prompt": wf, "client_id": client_id})
    prompt_id = resp["prompt_id"]
    print(f"[gen] {args.model} | {args.width}x{args.height} | {steps} steps | cfg {cfg}")
    print(f"[gen] prompt_id {prompt_id}")

    # Polling the history endpoint: simple and good enough for a CLI.
    while True:
        time.sleep(2.0)
        try:
            hist = _get(f"{b.url}/history/{prompt_id}", timeout=10.0)
        except Exception:  # noqa: BLE001
            continue
        if prompt_id in hist:
            entry = hist[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                print("[FAIL] generation failed:")
                print(json.dumps(status, indent=2)[:3000])
                return 1
            elapsed = time.time() - started
            files = [
                img["filename"]
                for out in entry.get("outputs", {}).values()
                for img in out.get("images", [])
            ]
            print(f"[OK] {elapsed:.1f}s")
            for f in files:
                print(f"     {bk.OUT / f}")
            return 0


# --------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(prog="imggen", description=__doc__)
    p.add_argument("--backend", default=None, help="rdna3 | cuda (default: auto)")
    sub = p.add_subparsers(dest="cmd", required=True)

    up = sub.add_parser("up", help="start the backend")
    up.add_argument("--timeout", type=float, default=180.0)
    up.add_argument(
        "--attention", choices=list(ATTENTION), default="auto",
        help=(
            "auto (default, stable) | sdpa (~2x on Klein 4B, but overflows "
            "16 GB with the 9B) | split | subquad"
        ),
    )
    up.set_defaults(fn=cmd_up)

    down = sub.add_parser("down", help="stop the backend")
    down.set_defaults(fn=cmd_down)

    st = sub.add_parser("status", help="backend status")
    st.set_defaults(fn=cmd_status)

    pr = sub.add_parser("probe", help="GPU diagnostics for the backend")
    pr.set_defaults(fn=cmd_probe)

    ck = sub.add_parser("check", help="validate workflows against the live server")
    ck.set_defaults(fn=cmd_check)

    gen = sub.add_parser("gen", help="generate an image")
    gen.add_argument("prompt")
    gen.add_argument(
        "-n", "--negative", default="",
        help=(
            "INERT with Klein: at CFG 1.0 the negative term cancels out "
            "algebraically. Describe what you want in the positive prompt."
        ),
    )
    gen.add_argument(
        "-m", "--model", default="draft",
        help="draft (Klein 4B, fast) | krea2 (Krea 2 Turbo INT4, no refs) | final (Klein 9B, quality)",
    )
    gen.add_argument("-W", "--width", type=int, default=1024)
    gen.add_argument("-H", "--height", type=int, default=1024)
    gen.add_argument("-s", "--steps", type=int, default=None)
    gen.add_argument("--cfg", type=float, default=None)
    gen.add_argument("--seed", type=int, default=None)
    gen.add_argument("-b", "--batch", type=int, default=1)
    gen.add_argument("--prefix", default=None,
                     help="filename prefix for outputs (useful for datasets)")
    gen.add_argument(
        "--stitch", action="store_true",
        help=(
            "with multiple --ref: stitch them side by side instead of chaining "
            "ReferenceLatent. Often preserves each identity better."
        ),
    )
    gen.add_argument(
        "--ref", action="append", default=[],
        help=(
            "file in ComfyUI/input/ to use as a subject reference. "
            "Repeat the flag to combine several subjects in one scene."
        ),
    )
    gen.set_defaults(fn=cmd_gen)

    args = p.parse_args()
    return args.fn(bk.get(args.backend), args)


if __name__ == "__main__":
    sys.exit(main())
