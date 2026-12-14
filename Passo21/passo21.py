# ── Passo 21: Pesos de atenção com softmax (normalização das pontuações) ────
# 1. Reaproveita os seis embeddings manuais (6 x 3) do Passo 19 e o cálculo das pontuações
#    de atenção (produto escalar) para o token de consulta "mad" (x^2) do Passo 20.
# 2. Aplica torch.softmax(..., dim=0) para transformar as 6 pontuações brutas em 6 pesos
#    positivos que somam exatamente 1 (dim=0 percorre o único eixo do tensor 1-D).
# 3. Exibe cada token com seu peso de atenção, um gráfico de barras simples em texto e a
#    soma final para confirmar que a distribuição está normalizada (1.0000).

import torch  # PyTorch: tensores, produto escalar (torch.dot) e normalização (torch.softmax)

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

INDICE_CONSULTA = 1    # linha 1 = "mad" (x^2), token usado como consulta (query)
ESCALA_BARRA    = 100  # fator de escala para converter o peso (0..1) em blocos de barra


def criar_embeddings_exemplo(valores=VALORES_EMBEDDINGS):
    """Cria o tensor (num_tokens, dimensao) com os embeddings manuais de demonstração."""
    return torch.tensor(valores, dtype=torch.float32)  # formato (6, 3): 6 tokens, 3 números cada


def calcular_pontuacoes_atencao(entradas, indice_consulta=INDICE_CONSULTA):
    """Calcula a pontuação de atenção (produto escalar) entre o token de consulta e cada token."""
    consulta = entradas[indice_consulta]                      # linha da consulta, formato (3,)
    pontuacoes = torch.empty(entradas.shape[0])               # tensor vazio com 6 posições para preencher

    for i, x_i in enumerate(entradas):                        # percorre os 6 vetores de token
        pontuacoes[i] = torch.dot(consulta, x_i)              # similaridade entre a consulta e o token i

    return consulta, pontuacoes


def calcular_pesos_atencao(pontuacoes, dim=0):
    """Normaliza as pontuações brutas via softmax em pesos positivos que somam 1."""
    # dim=0 indica normalização ao longo do único eixo do tensor 1-D de pontuações
    return torch.softmax(pontuacoes, dim=dim)


def exibir_pesos_atencao(pesos, palavras=PALAVRAS, escala_barra=ESCALA_BARRA):
    """Exibe cada palavra com seu peso de atenção, uma barra proporcional e a soma total."""
    for palavra, peso in zip(palavras, pesos):
        barra = "█" * int(peso * escala_barra)                # gráfico de barras simples em texto
        print(f"  {palavra:<7} {peso:.4f}  {barra}")

    print(
        f"\nsoma = {pesos.sum():.4f}   "
        "<- agora é uma receita válida (deve imprimir 1.0000)"
    )


def executar():
    """Calcula e exibe os pesos de atenção normalizados (softmax) para a consulta 'mad'."""
    entradas = criar_embeddings_exemplo()
    consulta, pontuacoes = calcular_pontuacoes_atencao(entradas, INDICE_CONSULTA)
    pesos = calcular_pesos_atencao(pontuacoes, dim=0)
    exibir_pesos_atencao(pesos, palavras=PALAVRAS, escala_barra=ESCALA_BARRA)
    return entradas, consulta, pontuacoes, pesos


if __name__ == "__main__":
    executar()
