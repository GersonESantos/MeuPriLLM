# ── Passo 23: Autoatenção completa para todos os tokens de uma vez ──────────
# 1. Reaproveita os seis embeddings manuais (6 x 3) da frase "the mad hatter poured more tea"
#    introduzidos no Passo 19.
# 2. Generaliza o ciclo do Passo 22 (pontuação -> softmax -> soma ponderada) para todos os
#    tokens simultaneamente usando álgebra matricial:
#    - entradas @ entradas.T           -> matriz (6, 6) de pontuações de atenção
#    - torch.softmax(pontuacoes, -1)   -> matriz (6, 6) de pesos (cada linha soma 1)
#    - pesos @ entradas                -> matriz (6, 3) com um vetor de contexto por token
# 3. Exibe a matriz de pesos de atenção (6 x 6) em tabela e verifica que todas as linhas
#    somam 1.

import torch  # PyTorch: tensores, multiplicação de matrizes (@) e normalização (torch.softmax)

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

LARGURA_COLUNA = 9  # largura fixa de cada coluna na tabela da matriz de pesos de atenção


def criar_embeddings_exemplo(valores=VALORES_EMBEDDINGS):
    """Cria o tensor (num_tokens, dimensao) com os embeddings manuais de demonstração."""
    return torch.tensor(valores, dtype=torch.float32)  # formato (6, 3): 6 tokens, 3 números cada


def calcular_pontuacoes_atencao(entradas):
    """Compara todos os tokens entre si via produto matricial: (6, 3) @ (3, 6) -> (6, 6)."""
    return entradas @ entradas.T  # entrada [i, j] = produto escalar entre token i e token j


def calcular_pesos_atencao(pontuacoes, dim=-1):
    """Normaliza cada linha da matriz de pontuações via softmax para que todas somem 1."""
    # dim=-1: normaliza ao longo do último eixo (ao longo de cada linha da matriz)
    return torch.softmax(pontuacoes, dim=dim)


def calcular_vetores_contexto(pesos, entradas):
    """Combina os embeddings para todos os tokens de uma vez: (6, 6) @ (6, 3) -> (6, 3)."""
    return pesos @ entradas  # linha i = vetor de contexto (z^i) do token i


def exibir_matriz_pesos_atencao(
    pesos,
    palavras=PALAVRAS,
    largura_coluna=LARGURA_COLUNA,
):
    """Exibe a matriz de pesos de atenção em tabela e confirma que cada linha soma 1."""
    print("matriz de pesos de atenção:\n")
    cabecalho = f"{'':<{largura_coluna}}" + "".join(
        f"{palavra:>{largura_coluna}}" for palavra in palavras
    )
    print(cabecalho)

    for palavra, linha in zip(palavras, pesos):
        valores = "".join(f"{valor:>{largura_coluna}.3f}" for valor in linha)
        print(f"{palavra:<{largura_coluna}}{valores}")

    print("\nLinha i = 'quanto o token i presta atenção em cada token?'")
    print("Cada linha soma 1:", pesos.sum(dim=-1))


def executar():
    """Calcula a autoatenção completa para todos os 6 tokens e exibe a matriz de pesos."""
    entradas = criar_embeddings_exemplo()
    pontuacoes = calcular_pontuacoes_atencao(entradas)
    pesos = calcular_pesos_atencao(pontuacoes, dim=-1)
    vetores_contexto = calcular_vetores_contexto(pesos, entradas)
    exibir_matriz_pesos_atencao(
        pesos,
        palavras=PALAVRAS,
        largura_coluna=LARGURA_COLUNA,
    )
    return entradas, pontuacoes, pesos, vetores_contexto


if __name__ == "__main__":
    executar()
