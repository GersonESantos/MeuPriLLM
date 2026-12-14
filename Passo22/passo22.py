# ── Passo 22: Vetor de contexto (soma ponderada dos embeddings) ──────────────
# 1. Reaproveita os seis embeddings manuais (6 x 3) do Passo 19, as pontuações de
#    atenção (produto escalar) do Passo 20 e os pesos normalizados via softmax do Passo 21.
# 2. Calcula a soma ponderada com produto vetor-matriz: pesos @ entradas
#    ((6,) @ (6, 3) -> (3,)), combinando todos os tokens na proporção dos pesos de "mad".
# 3. Exibe o vetor original de "mad" ao lado do seu vetor de contexto (enriquecido pelos
#    vizinhos), concluindo o ciclo da atenção: pontuação -> softmax -> soma ponderada.

import torch  # PyTorch: tensores, produto escalar (torch.dot), softmax e produto vetor-matriz (@)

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

INDICE_CONSULTA = 1  # linha 1 = "mad" (x^2), token usado como consulta (query)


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


def calcular_vetor_contexto(pesos, entradas):
    """Combina todos os embeddings ponderados pelos pesos de atenção via produto vetor-matriz."""
    # Soma ponderada: (6,) @ (6, 3) -> (3,), ou seja, 0.14*the + 0.24*mad + 0.23*hatter + ...
    return pesos @ entradas


def exibir_vetor_contexto(
    entradas,
    vetor_contexto,
    palavras=PALAVRAS,
    indice_consulta=INDICE_CONSULTA,
):
    """Exibe o vetor original do token de consulta ao lado do seu vetor de contexto."""
    palavra_consulta = palavras[indice_consulta]
    print(f"'{palavra_consulta}' original:        ", entradas[indice_consulta])
    print(f"'{palavra_consulta}' com contexto:    ", vetor_contexto)
    print("\nÉ isso. Isso é atenção: pontuação -> softmax -> soma ponderada.")


def executar():
    """Calcula e exibe o vetor de contexto (soma ponderada) para a consulta 'mad'."""
    entradas = criar_embeddings_exemplo()
    consulta, pontuacoes = calcular_pontuacoes_atencao(entradas, INDICE_CONSULTA)
    pesos = calcular_pesos_atencao(pontuacoes, dim=0)
    vetor_contexto = calcular_vetor_contexto(pesos, entradas)
    exibir_vetor_contexto(
        entradas,
        vetor_contexto,
        palavras=PALAVRAS,
        indice_consulta=INDICE_CONSULTA,
    )
    return entradas, consulta, pontuacoes, pesos, vetor_contexto


if __name__ == "__main__":
    executar()
