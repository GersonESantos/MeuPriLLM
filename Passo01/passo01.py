# ── Passo 01: Verificação do ambiente e das bibliotecas ──────────────────────
# Verifica se as bibliotecas essenciais do projeto estão instaladas, exibe a
# versão de cada uma e confirma se o PyTorch está enxergando a GPU (CUDA).

from importlib.metadata import version

for pkg in ["torch", "tiktoken", "matplotlib"]:
    try:
        print(f"{pkg:<12} {version(pkg)}")
    except Exception:
        print(f"{pkg:<12} ❌ NOT INSTALLED  ->  python -m pip install {pkg}")

try:
    import torch

    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"{'cuda':<12} ✅ {torch.version.cuda} ({gpu} — {vram_gb:.1f} GB)")
    else:
        print(f"{'cuda':<12} ⚠️  Indisponível (rodando em CPU)")
except ImportError:
    pass
