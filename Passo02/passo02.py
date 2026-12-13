# ── Passo 02: Configuração de dispositivo, velocidade e memória ─────────────
# 1. Importa o PyTorch e seleciona automaticamente o melhor hardware (GPU ou CPU).
# 2. Define a chave FAST para alternar entre execuções rápidas e treino completo.
# 3. Cria free(), um auxiliar para liberar RAM e memória da GPU entre modelos grandes.

import gc
import torch  # PyTorch: tensores, gradientes automáticos e suporte a GPU


def pick_device():
    """Retorna o melhor dispositivo disponível: 'cuda' (NVIDIA), 'mps' (Apple) ou 'cpu'."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        major, minor = map(int, torch.__version__.split(".")[:2])
        if (major, minor) >= (2, 9):  # versões antigas de MPS têm instabilidades numéricas
            return torch.device("mps")
    return torch.device("cpu")


# ── Controle de velocidade ──────────────────────────────────────────────────
# FAST = True  -> treinos mais curtos, ideal para testes rápidos e validação.
# FAST = False -> treino completo: melhores resultados, porém mais demorado.
FAST = True

device = pick_device()


# ── Limpeza de memória ──────────────────────────────────────────────────────
# LLMs consomem bastante memória. Após usar um modelo, fazemos `del modelo` e
# chamamos free() para liberar espaço antes do próximo passo.
def free():
    """Chame após `del algum_modelo` para devolver a memória ao sistema/GPU."""
    gc.collect()  # Python: libera objetos sem referência
    if device.type == "cuda":
        torch.cuda.empty_cache()  # GPU NVIDIA: devolve memória em cache
    elif device.type == "mps":
        torch.mps.empty_cache()  # GPU Apple: devolve memória em cache


if __name__ == "__main__":
    if device.type == "cuda":
        gpu = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"Executando em: cuda ✅ ({gpu} — {vram_gb:.1f} GB)")
    elif device.type == "mps":
        print("Executando em: mps ✅ (Apple Silicon GPU)")
    else:
        print("Executando em: cpu ⚠️")
        print("  Nenhuma GPU encontrada. Tudo funciona, mas os passos de treino serão mais lentos.")

    print(f"Modo FAST:     {FAST}  (altere a variável FAST no topo do arquivo se quiser mudar)")
    print("\n💾 Cada modelo de 124M parâmetros ocupa ~650 MB, e o treino exige várias vezes")
    print("   isso. Usaremos free() ao terminar com cada modelo para liberar memória.")
