"""GPU backend definitions and discovery.

Each backend is an isolated Python environment with its own PyTorch build. ROCm
and CUDA need mutually incompatible builds, so they share `models/` and little
else.

Everything resolves relative to the repo root, so the project works from any
path on any machine.

Environment:
    FORGE_BACKEND   backend to use (rdna3 | cuda). Auto-detected by default.
    FORGE_HOST      ComfyUI bind address (default 127.0.0.1)
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
OUT = ROOT / "out"
RUN_DIR = ROOT / "server" / ".run"

HOST = os.environ.get("FORGE_HOST", "127.0.0.1")

# PyTorch indexes per GPU family. gfx110X covers RDNA3, including the Radeon
# 780M / gfx1103 found in Ryzen 8000G/7040 chips and the Z1 Extreme (ROG Ally
# X) — which ROCm's official matrix omits but the nightly channel does compile.
TORCH_INDEX = {
    "rdna3": "https://rocm.nightlies.amd.com/v2/gfx110X-all/",
    "cuda": "https://download.pytorch.org/whl/cu128",
}


@dataclass(frozen=True)
class Backend:
    name: str
    port: int
    label: str
    env: dict[str, str] = field(default_factory=dict)
    extra_args: list[str] = field(default_factory=list)

    @property
    def venv(self) -> Path:
        return ROOT / "backends" / self.name

    @property
    def comfy(self) -> Path:
        return self.venv / "ComfyUI"

    @property
    def python(self) -> Path:
        # Windows venvs use Scripts/; POSIX ones use bin/.
        win = self.venv / "Scripts" / "python.exe"
        return win if win.exists() else self.venv / "bin" / "python"

    @property
    def input_dir(self) -> Path:
        return self.comfy / "input"

    @property
    def url(self) -> str:
        host = "127.0.0.1" if HOST in ("0.0.0.0", "::") else HOST
        return f"http://{host}:{self.port}"

    @property
    def torch_index(self) -> str:
        return TORCH_INDEX[self.name]

    def installed(self) -> bool:
        return self.python.exists() and (self.comfy / "main.py").exists()

    def launch_env(self) -> dict[str, str]:
        return {**os.environ, **self.env}

    def model_paths_config(self) -> Path:
        """Write the model-paths YAML pointing at this repo.

        Regenerated on every start: ComfyUI requires an absolute path, and that
        path depends on where the project was cloned.
        """
        cfg = RUN_DIR / "extra_model_paths.yaml"
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        base = MODELS.as_posix().rstrip("/") + "/"
        cfg.write_text(
            "# Auto-generated on every start. Do not edit by hand.\n"
            "# Shared model folder across backends: avoids duplicating\n"
            "# tens of GB per GPU.\n"
            "forge:\n"
            f"    base_path: {base}\n"
            "    unet: unet\n"
            "    diffusion_models: diffusion_models\n"
            "    text_encoders: text_encoders\n"
            "    clip: text_encoders\n"
            "    vae: vae\n"
            "    loras: loras\n"
            "    checkpoints: checkpoints\n",
            encoding="utf-8",
        )
        return cfg

    def launch_cmd(self, extra: list[str] | None = None) -> list[str]:
        return [
            str(self.python),
            str(self.comfy / "main.py"),
            "--port", str(self.port),
            "--listen", HOST,
            "--extra-model-paths-config", str(self.model_paths_config()),
            "--output-directory", str(OUT),
            *self.extra_args,
            *(extra or []),
        ]


BACKENDS: dict[str, Backend] = {
    # RDNA3 iGPUs (gfx110X): Radeon 780M in Ryzen 8000G/7040, Z1 Extreme...
    "rdna3": Backend(
        name="rdna3",
        port=8288,
        label="AMD RDNA3 / ROCm",
        env={
            # Do NOT set HSA_OVERRIDE_GFX_VERSION: the rocm.nightlies
            # gfx110X-all wheel ships gfx1103 compiled natively (verified via
            # torch.cuda.get_arch_list()). Forcing 11.0.0 would only mask the
            # real target.
            "HIP_VISIBLE_DEVICES": "0",
        },
        # Attention is chosen at launch; the optimum depends on model size.
        # Measured on a 780M @1024x1024:
        #
        #   model     | auto      | sdpa                  | sdpa memory
        #   Klein 4B  | 18.5 s/it | 9.9 s/it  (~2x)       | contained
        #   Klein 9B  | 34.5 s/it | 31.2 s/it (~10%)      | overflows, thrashes
        extra_args=[],
    ),
    # Discrete NVIDIA GPU.
    "cuda": Backend(
        name="cuda",
        port=8289,
        label="NVIDIA CUDA",
        env={"CUDA_VISIBLE_DEVICES": "0"},
        extra_args=[],
    ),
}


def detect_gpu() -> str | None:
    """Guess the right backend by inspecting the hardware present."""
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=15, check=False,
            )
            if out.returncode == 0 and out.stdout.strip():
                return "cuda"
        except (OSError, subprocess.SubprocessError):
            pass

    if os.name == "nt":
        # WMI lists GPUs without needing compute drivers installed.
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_VideoController).Name"],
                capture_output=True, text=True, timeout=25, check=False,
            )
            names = out.stdout.lower()
            if "nvidia" in names:
                return "cuda"
            if "radeon" in names or "amd" in names:
                return "rdna3"
        except (OSError, subprocess.SubprocessError):
            pass
    elif shutil.which("rocminfo") or Path("/sys/class/kfd").exists():
        return "rdna3"

    return None


def installed_backends() -> list[str]:
    return [name for name, b in BACKENDS.items() if b.installed()]


def get(name: str | None = None) -> Backend:
    """Resolve the backend: explicit, from env, or the only one installed."""
    key = name or os.environ.get("FORGE_BACKEND")

    if not key:
        found = installed_backends()
        if len(found) == 1:
            key = found[0]
        elif found:
            raise SystemExit(
                f"multiple backends installed ({', '.join(found)}). "
                "Pick one with --backend or the FORGE_BACKEND variable."
            )
        else:
            raise SystemExit(
                "no backend installed. Run the installer:\n"
                "    python install.py"
            )

    if key not in BACKENDS:
        raise SystemExit(
            f"unknown backend: {key!r} (available: {', '.join(BACKENDS)})"
        )
    return BACKENDS[key]
