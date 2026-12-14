# ── Passo 26: Autoatenção encapsulada em nn.Module com nn.Linear ──────────────
# 1. Reaproveita os seis embeddings manuais (6 x 3) da frase "the mad hatter poured more tea"
#    (Passo 19) e a mesma matemática de autoatenção escalada com Q, K e V do Passo 25.
# 2. Encapsula o mecanismo na classe SelfAttention (subclasse de torch.nn.Module), seguindo
#    as duas regras fundamentais de qualquer módulo PyTorch:
#    - __init__ : cria as camadas/parâmetros treináveis (três camadas nn.Linear para Q, K e V)
#    - forward  : define como a entrada vira saída (chamado automaticamente por modulo(x))
# 3. Instancia SelfAttention(d_in=3, d_out=2) com semente 789, executa a passagem direta
#    (forward pass) sobre os embeddings e exibe os vetores de contexto (6 x 2) com autograd ativo.

import torch        # PyTorch: tensores, multiplicação de matrizes (@), softmax e semente aleatória
import torch.nn as nn  # módulos de redes neurais: nn.Module (classe base) e nn.Linear (camada linear)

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

SEMENTE        = 789    # fixa o gerador aleatório para reproduzir exatamente os pesos de nn.Linear
DIMENSAO_SAIDA = 2      # d_out = 2: projeta cada token de 3 para 2 dimensões
USAR_VIES_QKV  = False  # qkv_bias = False: projeções lineares puras (x @ W), sem termo de viés


class SelfAttention(nn.Module):
    """Módulo PyTorch de autoatenção escalada com projeções treináveis nn.Linear para Q, K e V."""

    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()  # sempre chamar primeiro em qualquer subclasse de nn.Module
        # nn.Linear(d_in, d_out) encapsula uma matriz treinável de projeção ("x @ W") como camada
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        """Calcula os vetores de contexto para a sequência x de formato (tokens, d_in)."""
        consultas = self.W_query(x)  # (tokens, d_out): o que cada token está procurando
        chaves    = self.W_key(x)    # (tokens, d_out): o que cada token anuncia sobre si
        valores   = self.W_value(x)  # (tokens, d_out): o que cada token realmente contribui

        pontuacoes = consultas @ chaves.T  # (tokens, tokens): alinhamento entre cada query e key
        pesos = torch.softmax(
            pontuacoes / (chaves.shape[-1] ** 0.5),  # escala por raiz(d_k) antes do softmax
            dim=-1,                                  # normaliza cada linha para somar 1
        )
        return pesos @ valores  # (tokens, d_out): vetor de contexto de cada token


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


def exibir_resultados(vetores_contexto):
    """Exibe os vetores de contexto produzidos pelo módulo SelfAttention."""
    print("vetores de contexto (SelfAttention):\n", vetores_contexto)


def executar():
    """Executa a autoatenção encapsulada em SelfAttention sobre os 6 tokens e exibe o resultado."""
    entradas = criar_embeddings_exemplo()
    dimensao_entrada = entradas.shape[1]

    sa = criar_modulo_atencao(
        dimensao_entrada,
        dimensao_saida=DIMENSAO_SAIDA,
        qkv_bias=USAR_VIES_QKV,
        semente=SEMENTE,
    )
    vetores_contexto = sa(entradas)  # chamar o módulo executa forward() com suporte a hooks e autograd

    exibir_resultados(vetores_contexto)
    return entradas, sa, vetores_contexto


if __name__ == "__main__":
    executar()
