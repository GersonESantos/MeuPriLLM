# ── Passo 03: Referência rápida de tensores no PyTorch ──────────────────────
# 1. Cria um tensor 2-D (matriz) e demonstra as operações mais usadas em LLMs.
# 2. Cobre formato (shape), indexação, transposição, multiplicação e reshape.
# 3. Apresenta sum, softmax, argmax, item() e os conceitos no_grad() e .to(device).

import torch  # PyTorch: tensores, operações matriciais e gradientes automáticos


def executar_referencia():
    """Referência de bolso do PyTorch. Execute, leia a saída e siga em frente."""
    # Tensor 2-D: 2 linhas x 3 colunas (números de ponto flutuante)
    t = torch.tensor([[1.0, 2.0, 3.0],
                      [4.0, 5.0, 6.0]])

    # ── Formato e indexação ─────────────────────────────────────────────────
    print("shape        ", t.shape)                            # torch.Size([2, 3]) <- linhas, colunas
    print("t[1]         ", t[1])                               # indexação: 2ª linha (Python começa em 0)
    print("t[:, 0]      ", t[:, 0])                            # ':' = todas as linhas; ', 0' = coluna 0

    # ── Operações matriciais e elemento a elemento ──────────────────────────
    print("t.T          ", t.T.shape)                          # transposta: troca linhas por colunas -> (3, 2)
    print("t @ t.T      ", (t @ t.T).shape)                    # '@' = multiplicação de matrizes -> (2, 2)
    print("t * 2        ", (t * 2)[0])                         # '*' = elemento a elemento (cada número separado)

    # ── Reduções, probabilidades e remodelagem ──────────────────────────────
    print("sum(dim=-1)  ", t.sum(dim=-1))                      # dim=-1 = ao longo do ÚLTIMO eixo (soma por linha)
    print("keepdim      ", t.sum(dim=-1, keepdim=True).shape)  # mantém o eixo para preservar o alinhamento -> (2, 1)
    print("softmax      ", torch.softmax(t, dim=-1)[0])        # converte pontuações em probabilidades que somam 1
    print("argmax       ", t.argmax(dim=-1))                   # índice do maior valor em cada linha
    print("view         ", t.view(3, 2).shape)                 # remodela sem copiar (mesmos 6 números, nova grade)
    print("item()       ", t[0, 0].item())                     # extrai um único número como float comum do Python

    # ── Mais duas ideias que você vai encontrar ─────────────────────────────
    #   torch.no_grad() -> "não rastreie gradientes aqui" (mais rápido; usado na inferência/predição)
    #   .to(device)     -> move um tensor ou modelo para a GPU (ou dispositivo escolhido no Passo 02)
    print("\n📌 Mais duas ideias essenciais nos próximos passos:")
    print("   torch.no_grad() -> desativa o rastreamento de gradientes (mais rápido ao apenas prever)")
    print("   .to(device)     -> move tensores ou modelos para a GPU/CPU definida no Passo 02")


if __name__ == "__main__":
    executar_referencia()
