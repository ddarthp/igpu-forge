"""ComfyUI API-format workflow construction.

Node names are never guessed: `validate_against_server()` diffs the graph
against the live ComfyUI `/object_info` and reports exactly what is missing. A
workflow with a bad node fails with a useful message, not an opaque 400.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    """A full profile: DiT + its text encoder + sampling defaults.

    Each Klein variant ships its own encoder — they only share the VAE.
    """

    unet: str
    clip: str
    clip_type: str
    steps: int
    cfg: float
    sampler: str = "euler"
    scheduler: str = "simple"
    vae: str = "flux2-vae.safetensors"
    # ReferenceLatent is a FLUX Kontext mechanism. Krea 2 is a different
    # architecture (Qwen3-VL conditioning) and rejects it with a tensor
    # mismatch, so subject references only work on the Klein profiles.
    supports_reference: bool = True
    # GGUF weights need city96's loader; plain safetensors use the stock one.
    loader: str = "UnetLoaderGGUF"
    weight_dtype: str = "default"


VAE = "flux2-vae.safetensors"

MODELS: dict[str, ModelSpec] = {
    # Draft: cheap to iterate. NOT a preview of "final" — it uses a different
    # text encoder, so the same prompt yields a different composition.
    "draft": ModelSpec(
        unet="flux-2-klein-4b-Q8_0.gguf",
        clip="qwen_3_4b_fp4_flux2.safetensors",
        clip_type="flux2",
        steps=4,
        cfg=1.0,
    ),
    # Final output.
    "final": ModelSpec(
        unet="flux-2-klein-9b-Q8_0.gguf",
        clip="qwen_3_8b_fp8mixed.safetensors",
        clip_type="flux2",
        steps=25,
        cfg=1.0,
    ),
    # Krea 2 Turbo, 12.9B distilled to 8 steps, quantized to INT4 ConvRot.
    # On RDNA3 the W4A4 kernels hit the WMMA units directly, so this runs far
    # faster than its parameter count suggests. Different family from Klein:
    # its own text encoder (Qwen3-VL 4B) and VAE (Qwen Image).
    "krea2": ModelSpec(
        unet="krea2_turbo_convrot_int4_fast.safetensors",
        clip="qwen3vl_4b_fp8_scaled.safetensors",
        clip_type="krea2",
        steps=8,
        cfg=1.0,
        vae="qwen_image_vae.safetensors",
        loader="UNETLoader",
        supports_reference=False,
    ),
}


def _loader_node(spec: ModelSpec) -> dict:
    """Diffusion-model loader node for a profile.

    GGUF weights need city96's UnetLoaderGGUF; plain safetensors use ComfyUI's
    stock UNETLoader, which also takes a weight_dtype.
    """
    if spec.loader == "UnetLoaderGGUF":
        return {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": spec.unet}}
    return {
        "class_type": "UNETLoader",
        "inputs": {"unet_name": spec.unet, "weight_dtype": spec.weight_dtype},
    }


def build_workflow(
    prompt: str,
    negative: str = "",
    model: str = "draft",
    width: int = 1024,
    height: int = 1024,
    steps: int | None = None,
    cfg: float | None = None,
    seed: int | None = None,
    batch: int = 1,
    prefix: str | None = None,
) -> dict:
    if model not in MODELS:
        raise SystemExit(
            f"unknown model: {model!r} (available: {', '.join(MODELS)})"
        )
    spec = MODELS[model]

    steps = spec.steps if steps is None else steps
    cfg = spec.cfg if cfg is None else cfg
    seed = random.randint(0, 2**63 - 1) if seed is None else seed

    return {
        "1": _loader_node(spec),
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": spec.clip, "type": spec.clip_type},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": spec.vae},
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["2", 0]},
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative, "clip": ["2", 0]},
        },
        "6": {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": batch},
        },
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["6", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": spec.sampler,
                "scheduler": spec.scheduler,
                "denoise": 1.0,
            },
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["7", 0], "vae": ["3", 0]},
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {"images": ["8", 0], "filename_prefix": prefix or f"klein_{model}"},
        },
    }


def validate_against_server(workflow: dict, object_info: dict) -> list[str]:
    """Return the list of problems found. Empty means the graph is valid."""
    problems: list[str] = []

    for node_id, node in workflow.items():
        ct = node["class_type"]
        if ct not in object_info:
            problems.append(f"nodo {node_id}: class_type {ct!r} no existe en el server")
            continue

        spec_inputs = object_info[ct].get("input", {})
        known = set(spec_inputs.get("required", {})) | set(
            spec_inputs.get("optional", {}) or {}
        )
        for key in node["inputs"]:
            if key not in known:
                problems.append(
                    f"node {node_id} ({ct}): unknown input {key!r} "
                    f"(accepts: {sorted(known)})"
                )

    return problems


def check_choices(workflow: dict, object_info: dict) -> list[str]:
    """Check that the chosen files exist in the server's combo options."""
    problems: list[str] = []
    for node_id, node in workflow.items():
        ct = node["class_type"]
        if ct not in object_info:
            continue
        req = object_info[ct].get("input", {}).get("required", {})
        for key, value in node["inputs"].items():
            if isinstance(value, list):  # a link to another node
                continue
            options = _combo_options(req.get(key))
            if options is not None and value not in options:
                problems.append(
                    f"node {node_id} ({ct}): {key}={value!r} not available. "
                    f"Options: {options}"
                )
    return problems


def _combo_options(spec) -> list | None:
    """Extract options from a COMBO. ComfyUI uses two formats:

        [["a", "b"], {...}]                  <- classic
        ["COMBO", {"options": ["a", "b"]}]   <- newer
    """
    if not isinstance(spec, list) or not spec:
        return None
    if isinstance(spec[0], list):
        return spec[0]
    if spec[0] == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
        return spec[1].get("options")
    return None


def _require_reference_support(spec: ModelSpec, model: str) -> None:
    if not spec.supports_reference:
        usable = ", ".join(n for n, s in MODELS.items() if s.supports_reference)
        raise SystemExit(
            f"model {model!r} does not support image references: it is not a "
            "FLUX architecture, so ReferenceLatent does not apply. "
            f"Use one of: {usable}"
        )


def build_reference_workflow(
    prompt: str,
    reference: str,
    negative: str = "",
    model: str = "draft",
    width: int = 1024,
    height: int = 1024,
    steps: int | None = None,
    cfg: float | None = None,
    seed: int | None = None,
    batch: int = 1,
    prefix: str | None = None,
) -> dict:
    """Generate a new scene while keeping the subject of a reference image.

    The reference enters through the *conditioning* via ReferenceLatent, not
    through the initial latent: KSampler still starts from noise, so the scene
    is generated from scratch and only the subject carries over.

    `reference` is a filename inside ComfyUI/input/.
    """
    if model not in MODELS:
        raise SystemExit(
            f"unknown model: {model!r} (available: {', '.join(MODELS)})"
        )
    _require_reference_support(MODELS[model], model)
    spec = MODELS[model]

    steps = spec.steps if steps is None else steps
    cfg = spec.cfg if cfg is None else cfg
    seed = random.randint(0, 2**63 - 1) if seed is None else seed

    return {
        "1": _loader_node(spec),
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": spec.clip, "type": spec.clip_type},
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "10": {"class_type": "LoadImage", "inputs": {"image": reference}},
        "11": {"class_type": "FluxKontextImageScale", "inputs": {"image": ["10", 0]}},
        "12": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["11", 0], "vae": ["3", 0]},
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["2", 0]},
        },
        "13": {
            "class_type": "ReferenceLatent",
            "inputs": {"conditioning": ["4", 0], "latent": ["12", 0]},
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative, "clip": ["2", 0]},
        },
        "6": {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": batch},
        },
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["13", 0],
                "negative": ["5", 0],
                "latent_image": ["6", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": spec.sampler,
                "scheduler": spec.scheduler,
                "denoise": 1.0,
            },
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["7", 0], "vae": ["3", 0]},
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {"images": ["8", 0], "filename_prefix": prefix or f"klein_ref_{model}"},
        },
    }


def build_multiref_workflow(
    prompt: str,
    references: list[str],
    negative: str = "",
    model: str = "draft",
    width: int = 1024,
    height: int = 1024,
    steps: int | None = None,
    cfg: float | None = None,
    seed: int | None = None,
    batch: int = 1,
    prefix: str | None = None,
    method: str = "index",
) -> dict:
    """New scene keeping SEVERAL subjects, one per reference image.

    Each reference is chained onto the conditioning with its own
    ReferenceLatent; `FluxKontextMultiReferenceLatentMethod` decides how they
    are indexed. `index` treats them as independent subjects, which is what we
    want when putting two different people in one photo.
    """
    if model not in MODELS:
        raise SystemExit(
            f"unknown model: {model!r} (available: {', '.join(MODELS)})"
        )
    if not references:
        raise SystemExit("build_multiref_workflow needs at least one reference")
    _require_reference_support(MODELS[model], model)
    spec = MODELS[model]

    steps = spec.steps if steps is None else steps
    cfg = spec.cfg if cfg is None else cfg
    seed = random.randint(0, 2**63 - 1) if seed is None else seed

    wf: dict = {
        "1": _loader_node(spec),
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": spec.clip, "type": spec.clip_type},
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["2", 0]},
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative, "clip": ["2", 0]},
        },
        "6": {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": batch},
        },
    }

    # Each reference: load -> scale -> encode -> chained ReferenceLatent.
    cond_src = ["4", 0]
    nid = 100
    for ref in references:
        load, scale, enc, reflat = str(nid), str(nid + 1), str(nid + 2), str(nid + 3)
        wf[load] = {"class_type": "LoadImage", "inputs": {"image": ref}}
        wf[scale] = {
            "class_type": "FluxKontextImageScale",
            "inputs": {"image": [load, 0]},
        }
        wf[enc] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": [scale, 0], "vae": ["3", 0]},
        }
        wf[reflat] = {
            "class_type": "ReferenceLatent",
            "inputs": {"conditioning": cond_src, "latent": [enc, 0]},
        }
        cond_src = [reflat, 0]
        nid += 10

    wf["200"] = {
        "class_type": "FluxKontextMultiReferenceLatentMethod",
        "inputs": {"conditioning": cond_src, "reference_latents_method": method},
    }

    wf["7"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["1", 0],
            "positive": ["200", 0],
            "negative": ["5", 0],
            "latent_image": ["6", 0],
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": spec.sampler,
            "scheduler": spec.scheduler,
            "denoise": 1.0,
        },
    }
    wf["8"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["7", 0], "vae": ["3", 0]},
    }
    wf["9"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["8", 0], "filename_prefix": prefix or f"klein_multiref_{model}"},
    }
    return wf


def build_stitch_workflow(
    prompt: str,
    references: list[str],
    negative: str = "",
    model: str = "draft",
    width: int = 1024,
    height: int = 1024,
    steps: int | None = None,
    cfg: float | None = None,
    seed: int | None = None,
    batch: int = 1,
    prefix: str | None = None,
) -> dict:
    """Multi-subject by stitching references into ONE side-by-side image.

    Alternative to chaining ReferenceLatent: when chained, the first reference
    tends to dominate, whereas here both subjects reach the model with equal
    weight inside a single reference latent.
    """
    if model not in MODELS:
        raise SystemExit(
            f"unknown model: {model!r} (available: {', '.join(MODELS)})"
        )
    if len(references) < 2:
        raise SystemExit("build_stitch_workflow needs at least two references")
    _require_reference_support(MODELS[model], model)
    spec = MODELS[model]

    steps = spec.steps if steps is None else steps
    cfg = spec.cfg if cfg is None else cfg
    seed = random.randint(0, 2**63 - 1) if seed is None else seed

    wf: dict = {
        "1": _loader_node(spec),
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": spec.clip, "type": spec.clip_type},
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["2", 0]},
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative, "clip": ["2", 0]},
        },
        "6": {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": batch},
        },
    }

    # Load them all and stitch horizontally in a chain.
    for idx, ref in enumerate(references):
        wf[f"1{idx}0"] = {"class_type": "LoadImage", "inputs": {"image": ref}}

    stitched = ["100", 0]
    for idx in range(1, len(references)):
        node = f"2{idx}0"
        wf[node] = {
            "class_type": "ImageStitch",
            "inputs": {
                "image1": stitched,
                "image2": [f"1{idx}0", 0],
                "direction": "right",
                "match_image_size": True,
                "spacing_width": 0,
                "spacing_color": "white",
            },
        }
        stitched = [node, 0]

    wf["300"] = {"class_type": "FluxKontextImageScale", "inputs": {"image": stitched}}
    wf["301"] = {
        "class_type": "VAEEncode",
        "inputs": {"pixels": ["300", 0], "vae": ["3", 0]},
    }
    wf["302"] = {
        "class_type": "ReferenceLatent",
        "inputs": {"conditioning": ["4", 0], "latent": ["301", 0]},
    }

    wf["7"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["1", 0],
            "positive": ["302", 0],
            "negative": ["5", 0],
            "latent_image": ["6", 0],
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": spec.sampler,
            "scheduler": spec.scheduler,
            "denoise": 1.0,
        },
    }
    wf["8"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["7", 0], "vae": ["3", 0]},
    }
    wf["9"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["8", 0], "filename_prefix": prefix or f"klein_stitch_{model}"},
    }
    return wf
