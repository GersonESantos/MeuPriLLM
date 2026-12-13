# ── What this cell does ─────────────────────────────────────────────────────
# Installs the one library Colab doesn't ship with (tiktoken = GPT-2's tokenizer),
# then prints the version of each library so you know what you're running.
# The "%pip" at the start is a Jupyter/Colab command, not Python — it runs pip
# inside this notebook's environment.

# %pip install -q tiktoken  # Comando mágico do Jupyter/Colab; em .py, instale pelo terminal (pip install tiktoken)

from importlib.metadata import version     # a tiny helper that reads a package's version string

for pkg in ["torch", "tiktoken", "matplotlib"]:
    try:
        print(f"{pkg:<12} {version(pkg)}")   # {pkg:<12} = left-align in a 12-character column
    except Exception:
        print(f"{pkg:<12} ❌ NOT INSTALLED  ->  pip install {pkg}")