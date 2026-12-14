# ── Passo 27: Máscara causal (impedindo tokens de olhar para o futuro) ──────
# 1. Reaproveita os seis embeddings manuais (6 x 3) da frase "the mad hatter poured more tea"
#    (Passo 19) e o módulo SelfAttention(d_in=3, d_out=2) com semente 789 (Passo 26) para
#    projetar consultas (Q) e chaves (K) e calcular a matriz (6 x 6) de pontuações de atenção.
# 2. Constrói a máscara triangular superior com torch.triu(..., diagonal=1), onde 1 marca
#    posições futuras (acima da diagonal) e 0 mantém passado e presente (diagonal e abaixo).
# 3. Substitui as pontuações futuras por -inf com masked_fill(), escala por raiz de d_k e
#    aplica softmax linha a linha para zerar exatamente o triângulo superior (pesos causais).

import torch           # PyTorch: tensores, máscara triangular (triu), -inf, softmax e semente
import torch.nn as nn  # módulos de redes neurais: nn.Module (classe base) e nn.Linear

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

SEMENTE               = 789    # fixa o gerador aleatório para reproduzir exatamente os pesos do Passo 26
DIMENSAO_SAIDA        = 2      # d_out = 2: projeta cada token de 3 para 2 dimensões
USAR_VIES_QKV         = False  # qkv_bias = False: projeções lineares puras (x @ W), sem termo de viés
DESLOCAMENTO_DIAGONAL = 1      # diagonal=1: mantém a diagonal permitida e bloqueia apenas acima dela


class SelfAttention(nn.Module):
    """Módulo PyTorch de autoatenção escalada com projeções treináveis nn.Linear para Q, K e V."""

    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()  # sempre chamar primeiro em qualquer subclasse de nn.Module
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        """Calcula os vetores de contexto para a sequência x de formato (tokens, d_in)."""
        consultas = self.W_query(x)
        chaves    = self.W_key(x)
        valores   = self.W_value(x)

        pontuacoes = consultas @ chaves.T
        pesos = torch.softmax(pontuacoes / (chaves.shape[-1] ** 0.5), dim=-1)
        return pesos @ valores


def criar_embeddings_exemplo(valores=VALORES_EMBEDDINGS):
    """Cria o tensor (num_tokens, dimensao) com os embeddings manuais de demonstração."""
    return torch.tensor(valores, dtype=torch.float32)  # formato (6, 3): 6 tokens, 3 números cada


def criar_modulo_atencao(
    dimensao_entrada,
    dimensao_saida=DIMENSAO_SAIDA,
    qkv_bias=USAR_VIES_QKV,
    semente=SEMENTE,
):
    """Instancia o módulo SelfAttention com inicialização reproduzível dos pesos."""
    if semente is not None:
        torch.manual_seed(semente)  # garante a mesma inicialização de nn.Linear em toda execução
    return SelfAttention(dimensao_entrada, dimensao_saida, qkv_bias=qkv_bias)


def calcular_pontuacoes_atencao(sa, entradas):
    """Projeta consultas (Q) e chaves (K) com o módulo SelfAttention e calcula Q @ K^T."""
    consultas  = sa.W_query(entradas)  # (6, 2): o que cada token está procurando
    chaves     = sa.W_key(entradas)    # (6, 2): o que cada token anuncia sobre si
    pontuacoes = consultas @ chaves.T  # (6, 6): alinhamento bruto entre cada query e cada key
    return consultas, chaves, pontuacoes


def criar_mascara_causal(tamanho_contexto, diagonal=DESLOCAMENTO_DIAGONAL):
    """Cria a matriz triangular superior (1 = futuro bloqueado, 0 = passado/presente permitido)."""
    # torch.triu = "upper triangle": mantém valores na/acima da diagonal e zera o restante.
    # diagonal=1 desloca um passo acima para que cada token ainda possa olhar para si mesmo.
    return torch.triu(torch.ones(tamanho_contexto, tamanho_contexto), diagonal=diagonal)


def aplicar_mascara_causal(pontuacoes, mascara):
    """Substitui por -inf todas as pontuações marcadas como futuras (mascara == 1)."""
    # Onde mascara.bool() for True, grava -inf; no softmax, exp(-inf) = 0 exato.
    return pontuacoes.masked_fill(mascara.bool(), -torch.inf)


def calcular_pesos_causais(pontuacoes_mascaradas, chaves, dim=-1):
    """Escala as pontuações mascaradas por raiz(d_k) e normaliza cada linha via softmax."""
    d_k = chaves.shape[-1]  # 2 = dimensão de cada vetor de chave (key)
    return torch.softmax(pontuacoes_mascaradas / (d_k ** 0.5), dim=dim)


def exibir_resultados(mascara, pontuacoes_mascaradas, pesos_causais):
    """Exibe a máscara triangular, as pontuações com -inf e os pesos causais pós-softmax."""
    print("a máscara (1 = bloquear):\n", mascara)
    print("\npontuações com o futuro definido como -inf:\n", pontuacoes_mascaradas)
    print("\napós o softmax (observe o triângulo inferior limpo):\n", pesos_causais)


def executar():
    """Constrói a máscara causal, aplica -inf sobre o futuro e calcula os pesos causais."""
    entradas = criar_embeddings_exemplo()
    dimensao_entrada = entradas.shape[1]

    sa = criar_modulo_atencao(
        dimensao_entrada,
        dimensao_saida=DIMENSAO_SAIDA,
        qkv_bias=USAR_VIES_QKV,
        semente=SEMENTE,
    )
    _, chaves, pontuacoes = calcular_pontuacoes_atencao(sa, entradas)

    tamanho_contexto = pontuacoes.shape[0]  # 6 tokens na sequência
    mascara = criar_mascara_causal(tamanho_contexto, diagonal=DESLOCAMENTO_DIAGONAL)
    pontuacoes_mascaradas = aplicar_mascara_causal(pontuacoes, mascara)
    pesos_causais = calcular_pesos_causais(pontuacoes_mascaradas, chaves, dim=-1)

    exibir_resultados(mascara, pontuacoes_mascaradas, pesos_causais)
    return entradas, sa, pontuacoes, mascara, pontuacoes_mascaradas, pesos_causais


if __name__ == "__main__":
    executar()
