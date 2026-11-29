"""Reports what this machine can do: CPU-only dev, or GPU training with Mamba kernels.

    python -m scripts.check_env
"""
import platform

import torch

print("Python      ", platform.python_version(), platform.system())
print("PyTorch     ", torch.__version__)
print("CUDA        ", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
for mod in ("ultralytics", "timm", "einops", "mamba_ssm"):  # mamba_ssm optional
    try:
        m = __import__(mod)
        print(f"{mod:12s}", getattr(m, "__version__", "ok"))
    except Exception as e:  # noqa: BLE001
        print(f"{mod:12s} NOT AVAILABLE ({type(e).__name__})")
if not torch.cuda.is_available():
    print("\n-> CPU-only machine: use it for code, data checks and inference. Train on Colab (GPU).")
from hydrolens_ml.models.backbone.mamba import MAMBA_BACKEND  # noqa: E402

print("Mamba backend", MAMBA_BACKEND)
