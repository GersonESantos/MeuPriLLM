# ── Passo 17: Tabela de embeddings (torch.nn.Embedding) ─────────────────────
# 1. Fixa a semente aleatória (torch.manual_seed) para reproduzir exatamente os mesmos números.
# 2. Cria uma pequena tabela de embeddings (6 tokens, 3 números cada) com torch.nn.Embedding.
# 3. Exibe toda a tabela de pesos treináveis (inicialmente aleatórios) e comprova que consultar
#    o token 3 é exatamente "me devolva a linha 3 da tabela".
# 4. Consulta vários tokens de uma só vez ([2, 3, 5, 1]), retornando uma matriz (4, 3) — uma linha por ID.

import torch  # PyTorch: tensores e camadas neurais (torch.nn.Embedding)

SEMENTE            = 123           # fixa o gerador aleatório para resultados reprodutíveis
NUM_TOKENS         = 6             # tamanho do vocabulário de demonstração (linhas da tabela)
DIMENSAO_EMBEDDING = 3             # quantos números representam cada token (colunas da tabela)
TOKEN_UNICO        = [3]           # consulta individual: token de ID 3 -> formato (1, 3)
TOKENS_LOTE        = [2, 3, 5, 1]  # consulta em lote: 4 IDs de uma vez -> formato (4, 3)


def criar_tabela_embedding(
    num_tokens=NUM_TOKENS,
    dimensao_embedding=DIMENSAO_EMBEDDING,
    semente=SEMENTE,
):
    """Cria uma tabela de embeddings treinável (num_tokens x dimensao_embedding) no PyTorch."""
    if semente is not None:
        torch.manual_seed(semente)  # garante os mesmos pesos iniciais em toda execução
    # torch.nn.Embedding é uma tabela de consulta de pesos treináveis (números aleatórios antes do treino)
    return torch.nn.Embedding(num_embeddings=num_tokens, embedding_dim=dimensao_embedding)


def consultar_embeddings(tabela_embedding, token_ids):
    """Converte uma lista de IDs inteiros em tensor e devolve as linhas correspondentes da tabela."""
    tensor_ids = torch.tensor(token_ids, dtype=torch.long)
    return tabela_embedding(tensor_ids)


def executar():
    """Cria uma pequena tabela de embeddings e demonstra consultas individuais e em lote."""
    pequeno_embedding = criar_tabela_embedding()

    # .weight é a matriz de parâmetros treináveis; .data mostra apenas os números sem metadados de gradiente
    print("A tabela de consulta completa (6 x 3):\n", pequeno_embedding.weight.data, "\n")

    vetor_unico = consultar_embeddings(pequeno_embedding, TOKEN_UNICO)  # formato (1, 3)
    print(f"Token {TOKEN_UNICO[0]} vira:", vetor_unico.data)
    print(f"...que é exatamente a linha {TOKEN_UNICO[0]} da tabela. Essa é toda a operação.\n")

    vetores_lote = consultar_embeddings(pequeno_embedding, TOKENS_LOTE)  # formato (4, 3): uma linha por ID
    print(f"Vários de uma vez {TOKENS_LOTE}:\n", vetores_lote.data)

    return pequeno_embedding, vetor_unico, vetores_lote


if __name__ == "__main__":
    executar()
