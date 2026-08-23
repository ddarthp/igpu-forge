"""GPU backend probe.

Answers one question: does this PyTorch actually see the GPU we want, and which
architectures was it compiled for?

`arch_list` is the ground truth. A GPU can enumerate fine and still fail to
execute if no kernels were built for its target — which is why this ends with a
real matmul rather than a capability check.

    <venv>/bin/python server/gpu_probe.py
"""

import sys


def main() -> int:
    try:
        import torch
    except ImportError:
        print("[FAIL] torch is not installed in this environment")
        return 1

    print(f"torch            : {torch.__version__}")
    print(f"ROCm/HIP build   : {getattr(torch.version, 'hip', None)}")
    print(f"CUDA build       : {getattr(torch.version, 'cuda', None)}")

    available = torch.cuda.is_available()
    print(f"cuda.is_available: {available}")

    if not available:
        print("\n[FAIL] PyTorch sees no GPU through this path.")
        return 1

    print(f"device_count     : {torch.cuda.device_count()}")

    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"\n--- device {i} ---")
        print(f"  name       : {props.name}")
        print(f"  gcnArchName: {getattr(props, 'gcnArchName', None)}")
        print(f"  memory     : {props.total_memory / 1024**3:.2f} GiB")
        # On RDNA this counts WGPs, not CUs: 1 WGP = 2 CU.
        print(f"  multi_proc : {props.multi_processor_count}")

    try:
        print(f"\narch_list        : {torch.cuda.get_arch_list()}")
    except Exception as exc:  # noqa: BLE001
        print(f"\narch_list        : unavailable ({exc})")

    print("\n>>> running a real matmul on the GPU...")
    try:
        a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
        b = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
        c = (a @ b).float()
        torch.cuda.synchronize()
        print(f"[OK] fp16 matmul 2048x2048 -> mean={c.mean().item():.4f}")
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] the GPU enumerates but cannot execute: {exc}")
        return 1

    print("\n[OK] backend is functional")
    return 0


if __name__ == "__main__":
    sys.exit(main())
