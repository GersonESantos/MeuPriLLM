# ── Passo 30: Atenção multicabeças causal (MultiHeadAttention) ────────────────
# 1. Reaproveita os seis embeddings manuais (6 x 3) da frase "the mad hatter poured more tea"
#    (Passo 19) e empilha duas cópias em um lote (batch) de formato (2, 6, 3) para simular
#    duas frases processadas em paralelo.
# 2. Implementa a classe completa MultiHeadAttention(nn.Module) pronta para produção — o
#    mesmo módulo usado dentro de todos os modelos GPT nos próximos passos — unindo projeções
#    Q/K/V (Passo 26), máscara causal em register_buffer (Passo 27), dropout (Passo 29),
#    divisão em múltiplas cabeças via .view()/.transpose() e projeção final out_proj.
# 3. Instancia MultiHeadAttention(d_in=3, d_out=4, context_length=6, dropout=0.0, num_heads=2)
#    com semente 123, executa a passagem direta sobre o lote (2, 6, 3) -> (2, 6, 4) e exibe
#    os formatos e os vetores de contexto resultantes.

import torch           # PyTorch: tensores, máscara triangular (triu), -inf, softmax e semente
import torch.nn as nn  # módulos de redes neurais: nn.Module, nn.Linear e nn.Dropout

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

SEMENTE        = 123    # fixa o gerador aleatório para reproduzir exatamente os pesos iniciais
TAMANHO_LOTE   = 2      # empilha 2 cópias idênticas da frase -> lote de formato (2, 6, 3)
DIMENSAO_SAIDA = 4      # d_out = 4: dimensão total de saída dividida igualmente entre as cabeças
NUM_CABECAS    = 2      # num_heads = 2: cada cabeça recebe head_dim = 4 // 2 = 2 dimensões
TAXA_DROPOUT   = 0.0    # dropout = 0.0 aqui para saída determinística na validação do módulo
USAR_VIES_QKV  = False  # qkv_bias = False: projeções lineares puras (x @ W) para Q, K e V


class MultiHeadAttention(nn.Module):
    """Autoatenção causal multicabeças pronta para produção (usada em blocos Transformer/GPT)."""

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()  # sempre chamar primeiro em qualquer subclasse de nn.Module
        assert d_out % num_heads == 0, "d_out deve ser divisível igualmente entre as cabeças (num_heads)"

        self.d_out     = d_out
        self.num_heads = num_heads
        self.head_dim  = d_out // num_heads          # fatia de cada cabeça (ex.: 768 // 12 = 64; aqui 4 // 2 = 2)

        self.W_query  = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key    = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value  = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)      # mistura as saídas das cabeças de volta ao final
        self.dropout  = nn.Dropout(dropout)

        # register_buffer = guarda o tensor junto ao módulo (move para GPU e entra no state_dict),
        # mas sem marcá-lo como parâmetro treinável (o otimizador não tenta atualizar a máscara)
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):                            # x: (b, num_tokens, d_in)
        """Executa a atenção causal multicabeças sobre um lote de sequências (b, tokens, d_in)."""
        b, num_tokens, _ = x.shape

        chaves    = self.W_key(x)                    # (b, tokens, d_out)
        consultas = self.W_query(x)                  # (b, tokens, d_out)
        valores   = self.W_value(x)                  # (b, tokens, d_out)

        # Divide o último eixo em (num_heads, head_dim) e troca os eixos 1 e 2 para que cada
        # cabeça vire uma dimensão de lote independente: (b, heads, tokens, head_dim).
        # .view remodela sem copiar; .transpose(1, 2) troca a posição de tokens e heads.
        chaves    = chaves.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        consultas = consultas.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        valores   = valores.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        pontuacoes = consultas @ chaves.transpose(2, 3)              # (b, heads, tokens, tokens): pontuações por cabeça
        mascara_bool = self.mask.bool()[:num_tokens, :num_tokens]    # recorta a máscara para o tamanho atual da sequência
        pontuacoes.masked_fill_(mascara_bool, -torch.inf)            # sem espiar o futuro (_ = operação in-place)

        pesos = torch.softmax(pontuacoes / (chaves.shape[-1] ** 0.5), dim=-1)  # cada linha soma 1
        pesos = self.dropout(pesos)                                  # ativo apenas durante o treinamento (.train())

        vetores_contexto = (pesos @ valores).transpose(1, 2)         # (b, tokens, heads, head_dim)
        # .contiguous() reorganiza o layout de memória após o transpose para permitir o .view()
        vetores_contexto = vetores_contexto.contiguous().view(b, num_tokens, self.d_out)  # cola as cabeças: (b, tokens, d_out)
        return self.out_proj(vetores_contexto)                       # (b, tokens, d_out)


def criar_embeddings_exemplo(valores=VALORES_EMBEDDINGS):
    """Cria o tensor (num_tokens, dimensao) com os embeddings manuais de demonstração."""
    return torch.tensor(valores, dtype=torch.float32)  # formato (6, 3): 6 tokens, 3 números cada


def criar_lote_exemplo(entradas, tamanho_lote=TAMANHO_LOTE):
    """Empilha cópias dos embeddings em dim=0 para formar um lote (batch, num_tokens, d_in)."""
    return torch.stack([entradas] * tamanho_lote, dim=0)  # formato (2, 6, 3): 2 frases idênticas


def criar_atencao_multicabecas(
    dimensao_entrada,
    dimensao_saida=DIMENSAO_SAIDA,
    tamanho_contexto=len(PALAVRAS),
    taxa_dropout=TAXA_DROPOUT,
    num_cabecas=NUM_CABECAS,
    qkv_bias=USAR_VIES_QKV,
    semente=SEMENTE,
):
    """Instancia o módulo MultiHeadAttention com inicialização reproduzível dos pesos."""
    if semente is not None:
        torch.manual_seed(semente)  # garante a mesma inicialização de todas as camadas nn.Linear
    return MultiHeadAttention(
        d_in=dimensao_entrada,
        d_out=dimensao_saida,
        context_length=tamanho_contexto,
        dropout=taxa_dropout,
        num_heads=num_cabecas,
        qkv_bias=qkv_bias,
    )


def exibir_resultados(lote, saida):
    """Exibe os formatos de entrada/saída, os vetores de contexto e a mensagem de marco."""
    b, num_tokens, d_out = saida.shape
    print("entrada:", tuple(lote.shape))
    print(
        "saída  :",
        tuple(saida.shape),
        f"  ({b} frases, {num_tokens} tokens, {d_out} números cada)",
    )
    print("\nvetores de contexto (MultiHeadAttention):\n", saida)
    print("\n🎉 Você acabou de escrever a função mais importante da IA moderna.")


def executar():
    """Cria um lote de 2 frases, executa MultiHeadAttention e exibe formatos e vetores de contexto."""
    entradas = criar_embeddings_exemplo()
    lote = criar_lote_exemplo(entradas, tamanho_lote=TAMANHO_LOTE)

    tamanho_contexto = lote.shape[1]  # 6 tokens por sequência
    dimensao_entrada = lote.shape[2]  # 3 dimensões por embedding

    mha = criar_atencao_multicabecas(
        dimensao_entrada=dimensao_entrada,
        dimensao_saida=DIMENSAO_SAIDA,
        tamanho_contexto=tamanho_contexto,
        taxa_dropout=TAXA_DROPOUT,
        num_cabecas=NUM_CABECAS,
        qkv_bias=USAR_VIES_QKV,
        semente=SEMENTE,
    )
    saida = mha(lote)  # passagem direta completa: (2, 6, 3) -> (2, 6, 4)

    exibir_resultados(lote, saida)
    return entradas, lote, mha, saida


if __name__ == "__main__":
    executar()
