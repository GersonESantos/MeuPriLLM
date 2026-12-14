# ── Passo 19: Embeddings manuais em escala reduzida para autoatenção ────────
# 1. Define manualmente seis pequenos vetores de "embedding" para a frase
#    "the mad hatter poured more tea" para acompanhar cada número nos cálculos de atenção.
# 2. Organiza os vetores em um tensor PyTorch (6, 3): cada linha é um token (x^1..x^6)
#    e cada coluna representa uma das 3 dimensões do embedding.
# 3. Exibe o formato (shape) do tensor e lista cada token ao lado do seu vetor 3D.

import torch  # PyTorch: tensores para representar os embeddings de demonstração

PALAVRAS = ["the", "mad", "hatter", "poured", "more", "tea"]  # os 6 tokens da frase de exemplo

# Cada linha é um token (x^1 a x^6); cada coluna é uma das 3 dimensões do embedding
VALORES_EMBEDDINGS = [
    [0.43, 0.15, 0.89],  # the    (x^1)
    [0.55, 0.87, 0.66],  # mad    (x^2)
    [0.57, 0.85, 0.64],  # hatter (x^3)
    [0.22, 0.58, 0.33],  # poured (x^4)
    [0.77, 0.25, 0.10],  # more   (x^5)
    [0.05, 0.80, 0.55],  # tea    (x^6)
]


def criar_embeddings_exemplo(valores=VALORES_EMBEDDINGS):
    """Cria o tensor (num_tokens, dimensao) com os embeddings manuais de demonstração."""
    return torch.tensor(valores, dtype=torch.float32)  # formato (6, 3): 6 tokens, 3 números cada


def exibir_embeddings(entradas, palavras=PALAVRAS):
    """Exibe o formato do tensor de entrada e cada palavra ao lado de seu vetor de embedding."""
    num_tokens, dimensoes = entradas.shape
    print(entradas.shape, f"-> {num_tokens} tokens, {dimensoes} dimensões cada\n")

    for indice, (palavra, vetor) in enumerate(zip(palavras, entradas), start=1):
        coords = ", ".join(f"{valor:.2f}" for valor in vetor.tolist())
        print(f"x^{indice}  {palavra:<8} -> [{coords}]")


def executar():
    """Monta os 6 embeddings manuais em 3 dimensões e exibe formato e valores."""
    entradas = criar_embeddings_exemplo()
    exibir_embeddings(entradas, PALAVRAS)
    return entradas, PALAVRAS


if __name__ == "__main__":
    executar()
