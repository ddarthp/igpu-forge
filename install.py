"""igpu-forge installer.

One command gets the system ready to generate:

    python install.py                 # auto-detect GPU, fetch the 4B model
    python install.py --backend rdna3 # force a backend
    python install.py --with-9b       # add the quality model (+18 GB)
    python install.py --models-only   # only download weights

Idempotent: re-run it and it picks up whatever is missing. Downloads resume
if interrupted.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "server"))

import backends as bk  # noqa: E402

HF = "https://huggingface.co"

# (path relative to models/, url, approximate size in GB)
MODELS_BASE = [
    (
        "vae/flux2-vae.safetensors",
        f"{HF}/Comfy-Org/vae-text-encorder-for-flux-klein-9b/resolve/main"
        "/split_files/vae/flux2-vae.safetensors",
        0.31,
    ),
    (
        "unet/flux-2-klein-4b-Q8_0.gguf",
        f"{HF}/unsloth/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q8_0.gguf",
        4.01,
    ),
    (
        "text_encoders/qwen_3_4b_fp4_flux2.safetensors",
        f"{HF}/Comfy-Org/vae-text-encorder-for-flux-klein-4b/resolve/main"
        "/split_files/text_encoders/qwen_3_4b_fp4_flux2.safetensors",
        3.58,
    ),
]

# Krea 2 Turbo quantized to INT4 ConvRot. On RDNA3 these weights hit the WMMA
# INT4 units natively (comfy_kitchen's hip backend), so a 12.9B model runs
# ~7x faster than the 9B in GGUF, which has to dequantize to fp16 first.
MODELS_KREA2 = [
    (
        "diffusion_models/krea2_turbo_convrot_int4_fast.safetensors",
        f"{HF}/comfyanonymous/int4_tests/resolve/main"
        "/split_files/diffusion_models/krea2_turbo_convrot_int4_fast.safetensors",
        5.99,
    ),
    (
        "text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
        f"{HF}/Comfy-Org/Krea-2/resolve/main"
        "/text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
        4.88,
    ),
    (
        "vae/qwen_image_vae.safetensors",
        f"{HF}/Comfy-Org/Krea-2/resolve/main/vae/qwen_image_vae.safetensors",
        0.24,
    ),
]

MODELS_9B = [
    (
        "unet/flux-2-klein-9b-Q8_0.gguf",
        f"{HF}/unsloth/FLUX.2-klein-9B-GGUF/resolve/main/flux-2-klein-9b-Q8_0.gguf",
        9.29,
    ),
    (
        "text_encoders/qwen_3_8b_fp8mixed.safetensors",
        f"{HF}/Comfy-Org/vae-text-encorder-for-flux-klein-9b/resolve/main"
        "/split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors",
        8.07,
    ),
]

MODEL_DIRS = [
    "unet", "diffusion_models", "text_encoders", "vae", "loras", "checkpoints",
]

# ComfyUI declares torch in requirements.txt. Installing from there would
# pull the CUDA build from PyPI and clobber the ROCm one, so it is filtered
# out. kornia and spandrel depend on torch and send pip into endless
# backtracking, so they are installed separately with --no-deps.
SKIP_FROM_REQS = ("torch", "torchvision", "torchaudio", "torchsde", "kornia", "spandrel")
EXTRA_NO_DEPS = ["torchsde", "trampoline", "kornia", "kornia_rs", "spandrel", "gguf"]


def log(msg: str) -> None:
    print(f"\n>>> {msg}", flush=True)


def run(cmd: list[str], **kw) -> None:
    res = subprocess.run(cmd, **kw)
    if res.returncode != 0:
        raise SystemExit(f"failed: {' '.join(str(c) for c in cmd)}")


def check_python() -> None:
    if sys.version_info < (3, 10) or sys.version_info >= (3, 14):
        raise SystemExit(
            f"Python 3.10-3.13 required (you have {sys.version_info.major}."
            f"{sys.version_info.minor}). ComfyUI and the ROCm wheels do not "
            "support 3.14 yet."
        )


def make_venv(path: Path) -> Path:
    if not path.exists():
        run([sys.executable, "-m", "venv", str(path)])
    py = path / "Scripts" / "python.exe"
    if not py.exists():
        py = path / "bin" / "python"
    if not py.exists():
        raise SystemExit(f"could not create the venv at {path}")
    run([str(py), "-m", "pip", "install", "-q", "--upgrade", "pip"])
    return py


def install_backend(b: bk.Backend) -> None:
    log(f"backend {b.name} ({b.label})")
    py = make_venv(b.venv)

    log(f"PyTorch from {b.torch_index}")
    run([str(py), "-m", "pip", "install", "--index-url", b.torch_index,
         "torch", "torchvision", "torchaudio"])

    if not (b.comfy / "main.py").exists():
        log("cloning ComfyUI")
        run(["git", "clone", "--depth", "1",
             "https://github.com/comfyanonymous/ComfyUI.git", str(b.comfy)])

    gguf_node = b.comfy / "custom_nodes" / "ComfyUI-GGUF"
    if not gguf_node.exists():
        log("installing ComfyUI-GGUF")
        gguf_node.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--depth", "1",
             "https://github.com/city96/ComfyUI-GGUF.git", str(gguf_node)])

    log("ComfyUI dependencies")
    reqs = (b.comfy / "requirements.txt").read_text(encoding="utf-8").splitlines()
    filtered = [
        line for line in reqs
        if line.strip() and not line.startswith("#")
        and not line.split("=")[0].split(">")[0].split("<")[0].strip().lower()
        .startswith(SKIP_FROM_REQS)
    ]
    tmp = b.venv / "requirements-filtered.txt"
    tmp.write_text("\n".join(filtered) + "\n", encoding="utf-8")
    run([str(py), "-m", "pip", "install", "--extra-index-url", b.torch_index,
         "-r", str(tmp)])

    log("torch-dependent packages (installed without dependency resolution)")
    run([str(py), "-m", "pip", "install", "--no-deps", *EXTRA_NO_DEPS])

    log("verifying the GPU")
    run([str(py), str(ROOT / "server" / "gpu_probe.py")])


def install_mcp() -> None:
    log("MCP server (its own venv, no PyTorch)")
    py = make_venv(ROOT / "server" / ".venv")
    run([str(py), "-m", "pip", "install", "-r",
         str(ROOT / "server" / "requirements-mcp.txt")])


def download(dest: Path, url: str, size_gb: float) -> None:
    if dest.exists() and dest.stat().st_size > size_gb * 0.98 * 1024**3:
        print(f"    already there: {dest.name}")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"    downloading {dest.name} ({size_gb:.1f} GB)...", flush=True)

    # curl resumes interrupted downloads, which is what we want for GB files.
    if shutil.which("curl"):
        run(["curl", "-L", "-C", "-", "--retry", "5", "--retry-delay", "3",
             "-#", "-o", str(dest), url])
        return

    try:
        with urllib.request.urlopen(url) as r, dest.open("wb") as fh:
            shutil.copyfileobj(r, fh)
    except urllib.error.URLError as exc:
        raise SystemExit(f"could not download {url}: {exc}") from exc


def download_models(with_9b: bool, with_krea2: bool) -> None:
    for d in MODEL_DIRS:
        (bk.MODELS / d).mkdir(parents=True, exist_ok=True)

    items = list(MODELS_BASE)
    if with_krea2:
        items += MODELS_KREA2
    if with_9b:
        items += MODELS_9B
    total = sum(s for _, _, s in items)
    log(f"models ({total:.1f} GB)")
    for rel, url, size in items:
        download(bk.MODELS / rel, url, size)


def main() -> int:
    ap = argparse.ArgumentParser(description="igpu-forge installer")
    ap.add_argument("--backend", choices=list(bk.BACKENDS),
                    help="auto-detected from your hardware by default")
    ap.add_argument("--with-krea2", action="store_true",
                    help="also fetch Krea 2 Turbo INT4: 12.9B at ~128 s on an "
                         "RDNA3 iGPU thanks to native INT4 kernels (+11 GB)")
    ap.add_argument("--with-9b", action="store_true",
                    help="also fetch Klein 9B: high quality but ~15 min per "
                         "image on an iGPU (+18 GB)")
    ap.add_argument("--models-only", action="store_true")
    ap.add_argument("--skip-models", action="store_true")
    args = ap.parse_args()

    check_python()
    (bk.ROOT / "out").mkdir(exist_ok=True)

    if not args.models_only:
        name = args.backend or bk.detect_gpu()
        if not name:
            raise SystemExit(
                "no compatible GPU detected. Pick a backend manually:\n"
                "    python install.py --backend rdna3   (AMD RDNA3 / ROCm)\n"
                "    python install.py --backend cuda    (NVIDIA)"
            )
        if not args.backend:
            print(f"detected GPU -> backend '{name}'")
        install_backend(bk.BACKENDS[name])
        install_mcp()

    if not args.skip_models:
        download_models(args.with_9b, args.with_krea2)

    py = bk.BACKENDS[args.backend].python if args.backend else "<venv>/python"
    log("done")
    print(f"""
Try it:

    {py} server/imggen.py up
    {py} server/imggen.py gen "a red fox in a snowy forest, golden hour"
    {py} server/imggen.py down

MCP server for agents:

    server/.venv/.../python server/mcp_server.py                  # local (stdio)
    server/.venv/.../python server/mcp_server.py --transport http \\
        --host 0.0.0.0                                            # over network

Docs: docs/USAGE.md
""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
