# ── Passo 25: Autoatenção escalada com Query, Key e Value (Q, K, V) ─────────
# 1. Reaproveita os seis embeddings manuais (6 x 3) da frase "the mad hatter poured more tea"
#    (Passo 19) e projeta cada token em três papéis usando matrizes treináveis (3 x 2):
#    - Consultas (Queries): entradas @ W_query -> (6, 2) ("o que estou procurando?")
#    - Chaves    (Keys):    entradas @ W_key   -> (6, 2) ("o que anuncio sobre mim?")
#    - Valores   (Values):  entradas @ W_value -> (6, 2) ("o que de fato contribuo?")
# 2. Executa os mesmos três estágios da autoatenção (Passo 23), agora comparando Consultas
#    com Chaves, misturando Valores e escalando as pontuações por raiz de d_k:
#    - consultas @ chaves.T                   -> matriz (6, 6) de pontuações brutas
#    - pontuacoes / (d_k ** 0.5)              -> pontuações escaladas (estabilidade do softmax)
#    - torch.softmax(escaladas, dim=-1)       -> matriz (6, 6) de pesos (cada linha soma 1)
#    - pesos @ valores                        -> matriz (6, 2) com um vetor de contexto por token
# 3. Exibe as pontuações escaladas (6 x 6) e os vetores de contexto (6 x 2) de cada token.

import torch  # PyTorch: tensores, parâmetros (nn.Parameter), multiplicação (@) e softmax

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

SEMENTE        = 123  # fixa o gerador aleatório para reproduzir exatamente W_query, W_key e W_value
DIMENSAO_SAIDA = 2    # d_out = 2: projeta de 3 para 2 números (pequeno o bastante para inspecionar)


def criar_embeddings_exemplo(valores=VALORES_EMBEDDINGS):
    """Cria o tensor (num_tokens, dimensao) com os embeddings manuais de demonstração."""
    return torch.tensor(valores, dtype=torch.float32)  # formato (6, 3): 6 tokens, 3 números cada


def criar_pesos_qkv(dimensao_entrada, dimensao_saida=DIMENSAO_SAIDA, semente=SEMENTE):
    """Cria as matrizes de projeção W_query, W_key e W_value com formato (d_in, d_out)."""
    if semente is not None:
        torch.manual_seed(semente)  # garante os mesmos pesos aleatórios em toda execução

    # nn.Parameter marca o tensor como treinável; requires_grad=False apenas para inspeção didática
    w_query = torch.nn.Parameter(torch.rand(dimensao_entrada, dimensao_saida), requires_grad=False)  # (3, 2)
    w_key   = torch.nn.Parameter(torch.rand(dimensao_entrada, dimensao_saida), requires_grad=False)  # (3, 2)
    w_value = torch.nn.Parameter(torch.rand(dimensao_entrada, dimensao_saida), requires_grad=False)  # (3, 2)
    return w_query, w_key, w_value


def projetar_qkv(entradas, w_query, w_key, w_value):
    """Projeta os embeddings de entrada nos espaços de Query, Key e Value: (6, 3) @ (3, 2) -> (6, 2)."""
    consultas = entradas @ w_query  # (6, 2): o que cada token está procurando
    chaves    = entradas @ w_key    # (6, 2): o que cada token anuncia sobre si
    valores   = entradas @ w_value  # (6, 2): o que cada token realmente contribui
    return consultas, chaves, valores


def calcular_pontuacoes_atencao(consultas, chaves):
    """Compara cada consulta com cada chave via produto matricial: (6, 2) @ (2, 6) -> (6, 6)."""
    return consultas @ chaves.T  # entrada [i, j] = produto escalar entre query i e key j


def escalar_pontuacoes(pontuacoes, chaves):
    """Divide as pontuações por raiz(d_k) para evitar saturação do softmax em dimensões maiores."""
    d_k = chaves.shape[-1]  # 2 = quantos números cada vetor de chave (key) possui
    return pontuacoes / (d_k ** 0.5)


def calcular_pesos_atencao(pontuacoes_escaladas, dim=-1):
    """Normaliza cada linha das pontuações escaladas via softmax para que todas somem 1."""
    # dim=-1: normaliza ao longo do último eixo (ao longo de cada linha da matriz)
    return torch.softmax(pontuacoes_escaladas, dim=dim)


def calcular_vetores_contexto(pesos, valores):
    """Combina os vetores de valor ponderados pela atenção: (6, 6) @ (6, 2) -> (6, 2)."""
    return pesos @ valores  # linha i = vetor de contexto (z^i) do token i


def exibir_resultados(pontuacoes_escaladas, vetores_contexto):
    """Exibe a matriz de pontuações escaladas e os vetores de contexto produzidos."""
    print("pontuações escaladas:\n", pontuacoes_escaladas)
    print("\nvetores de contexto (um por token):\n", vetores_contexto)


def executar():
    """Calcula a autoatenção escalada com Q, K e V para todos os 6 tokens e exibe os resultados."""
    entradas = criar_embeddings_exemplo()
    dimensao_entrada = entradas.shape[1]

    w_query, w_key, w_value = criar_pesos_qkv(
        dimensao_entrada,
        dimensao_saida=DIMENSAO_SAIDA,
        semente=SEMENTE,
    )
    consultas, chaves, valores = projetar_qkv(entradas, w_query, w_key, w_value)

    pontuacoes = calcular_pontuacoes_atencao(consultas, chaves)
    pontuacoes_escaladas = escalar_pontuacoes(pontuacoes, chaves)
    pesos = calcular_pesos_atencao(pontuacoes_escaladas, dim=-1)
    vetores_contexto = calcular_vetores_contexto(pesos, valores)

    exibir_resultados(pontuacoes_escaladas, vetores_contexto)
    return (
        entradas,
        consultas,
        chaves,
        valores,
        pontuacoes,
        pontuacoes_escaladas,
        pesos,
        vetores_contexto,
    )


if __name__ == "__main__":
    executar()
