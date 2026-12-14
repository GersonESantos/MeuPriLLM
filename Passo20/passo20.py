# ── Passo 20: Pontuações de atenção (produto escalar) para um token de consulta
# 1. Reaproveita os seis embeddings manuais (6 x 3) da frase "the mad hatter poured more tea"
#    introduzidos no Passo 19.
# 2. Seleciona o token "mad" (índice 1, x^2) como consulta (query) e calcula uma pontuação de
#    atenção por token usando o produto escalar: torch.dot(a, b) = a[0]*b[0] + a[1]*b[1] + a[2]*b[2].
# 3. Exibe score(mad, token) para todos os 6 tokens e confere manualmente o primeiro produto
#    escalar comparando a soma explícita elemento a elemento com o resultado de torch.dot.

import torch  # PyTorch: tensores e produto escalar (torch.dot)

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

INDICE_CONSULTA    = 1  # linha 1 = "mad" (x^2), token usado como consulta (query)
INDICE_CONFERENCIA = 0  # linha 0 = "the" (x^1), usado na conferência manual do produto escalar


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


def produto_escalar_manual(vetor_a, vetor_b):
    """Calcula sum(a_i * b_i) elemento a elemento para conferir o resultado de torch.dot."""
    return sum(vetor_a[i] * vetor_b[i] for i in range(vetor_a.shape[0])).item()


def exibir_pontuacoes(
    pontuacoes,
    consulta,
    entradas,
    palavras=PALAVRAS,
    indice_consulta=INDICE_CONSULTA,
    indice_conferencia=INDICE_CONFERENCIA,
):
    """Exibe cada pontuação de atenção e compara o cálculo manual com torch.dot."""
    palavra_consulta = palavras[indice_consulta]

    for palavra, pontuacao in zip(palavras, pontuacoes):
        print(f"  score({palavra_consulta}, {palavra:<7}) = {pontuacao:.4f}")

    print("\n(O produto escalar de dois vetores a, b é simplesmente sum(a_i * b_i).)")
    conferencia = produto_escalar_manual(consulta, entradas[indice_conferencia])
    print("Conferência manual:", conferencia, "vs", pontuacoes[indice_conferencia].item())


def executar():
    """Calcula e exibe as pontuações de atenção entre 'mad' e todos os tokens da frase."""
    entradas = criar_embeddings_exemplo()
    consulta, pontuacoes = calcular_pontuacoes_atencao(entradas, INDICE_CONSULTA)
    exibir_pontuacoes(
        pontuacoes,
        consulta,
        entradas,
        palavras=PALAVRAS,
        indice_consulta=INDICE_CONSULTA,
        indice_conferencia=INDICE_CONFERENCIA,
    )
    return entradas, consulta, pontuacoes


if __name__ == "__main__":
    executar()