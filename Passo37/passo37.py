# ── Passo 37: Bloco Transformer completo (TransformerBlock) ──────────────────
# 1. Reaproveita todas as peças construídas nos passos anteriores para manter o
#    script autocontido: MultiHeadAttention (Passo 30), GPT_CONFIG_124M (Passo 31),
#    LayerNorm (Passo 33), GELU (Passo 34), FeedForward (Passo 35) e conexões
#    residuais (Passo 36).
# 2. Define a classe reutilizável TransformerBlock(nn.Module) com arquitetura
#    Pre-LN em dois sub-blocos — atenção multicabeças ("olhar ao redor") e rede
#    feed-forward ("pensar sobre o contexto") —, cada um seguindo o fluxo
#    "guardar atalho -> LayerNorm -> subcamada -> Dropout -> somar atalho".
# 3. Instancia TransformerBlock(GPT_CONFIG_124M) com semente 123, executa a
#    passagem direta sobre um lote aleatório (2, 4, 768) e confirma que o formato
#    é preservado integralmente, exibindo também os 7.085.568 parâmetros do bloco.

import torch           # PyTorch: tensores aleatórios, máscara triangular, softmax, ops da GELU e semente
import torch.nn as nn  # módulos de redes neurais: nn.Module, nn.Parameter, nn.Sequential, nn.Linear e nn.Dropout

# Mesmo dicionário de hiperparâmetros do GPT-2 pequeno definido no Passo 31
GPT_CONFIG_124M = {
    "vocab_size":     50257,   # quantos tokens diferentes existem (BPE do GPT-2, Passo 13)
    "context_length": 1024,    # máximo de tokens que o modelo consegue observar de uma só vez
    "emb_dim":        768,     # quantidade de números por token em toda a arquitetura
    "n_heads":        12,      # cabeças de atenção por bloco Transformer (Passo 30)
    "n_layers":       12,      # quantos blocos Transformer são empilhados em sequência
    "drop_rate":      0.1,     # probabilidade de dropout durante o treinamento (Passo 29)
    "qkv_bias":       False,   # adicionar termos de viés às projeções Q/K/V?
}

SEMENTE        = 123   # fixa o gerador aleatório para reproduzir pesos, entrada e dropout
EPSILON        = 1e-5  # constante de estabilidade numérica usada em LayerNorm (Passo 33)
FATOR_EXPANSAO = 4     # fator de expansão da camada oculta de FeedForward (Passo 35: 768 -> 3072 -> 768)
TAMANHO_LOTE   = 2     # quantidade de sequências no lote de demonstração (batch=2)
NUM_TOKENS     = 4     # quantidade de tokens por sequência no lote de demonstração (tokens=4)


class MultiHeadAttention(nn.Module):
    """Autoatenção causal multicabeças pronta para produção (Passo 30)."""

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()  # sempre chamar primeiro em qualquer subclasse de nn.Module
        assert d_out % num_heads == 0, "d_out deve ser divisível igualmente entre as cabeças (num_heads)"

        self.d_out     = d_out
        self.num_heads = num_heads
        self.head_dim  = d_out // num_heads          # fatia de cada cabeça (ex.: 768 // 12 = 64)

        self.W_query  = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key    = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value  = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)      # mistura as saídas das cabeças de volta ao final
        self.dropout  = nn.Dropout(dropout)

        # register_buffer guarda a máscara causal junto ao módulo sem marcá-la como parâmetro treinável
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):                            # x: (b, num_tokens, d_in)
        """Executa a atenção causal multicabeças sobre um lote de sequências (b, tokens, d_in)."""
        b, num_tokens, _ = x.shape

        chaves    = self.W_key(x)                    # (b, tokens, d_out)
        consultas = self.W_query(x)                  # (b, tokens, d_out)
        valores   = self.W_value(x)                  # (b, tokens, d_out)

        # Divide o último eixo em (num_heads, head_dim) e coloca as cabeças no eixo 1: (b, heads, tokens, head_dim)
        chaves    = chaves.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        consultas = consultas.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        valores   = valores.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        pontuacoes = consultas @ chaves.transpose(2, 3)              # (b, heads, tokens, tokens)
        mascara_bool = self.mask.bool()[:num_tokens, :num_tokens]    # recorta a máscara para o tamanho da sequência
        pontuacoes.masked_fill_(mascara_bool, -torch.inf)            # sem espiar o futuro (_ = operação in-place)

        pesos = torch.softmax(pontuacoes / (chaves.shape[-1] ** 0.5), dim=-1)
        pesos = self.dropout(pesos)                                  # ativo apenas durante o treinamento (.train())

        vetores_contexto = (pesos @ valores).transpose(1, 2)         # (b, tokens, heads, head_dim)
        vetores_contexto = vetores_contexto.contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(vetores_contexto)                       # (b, tokens, d_out)


class LayerNorm(nn.Module):
    """Camada reutilizável de Layer Normalization compatível com GPT-2 (Passo 33)."""

    def __init__(self, emb_dim, eps=EPSILON):
        super().__init__()  # sempre chamar primeiro em qualquer subclasse de nn.Module
        self.eps   = eps                                   # constante minúscula para nunca dividir por zero
        self.scale = nn.Parameter(torch.ones(emb_dim))     # treinável: começa em 1 ("sem alteração")
        self.shift = nn.Parameter(torch.zeros(emb_dim))    # treinável: começa em 0 ("sem alteração")

    def forward(self, x):                                  # x: (..., emb_dim)
        """Normaliza o último eixo de x para média ~0 e variância ~1 e aplica scale/shift aprendíveis."""
        media = x.mean(dim=-1, keepdim=True)
        # unbiased=False: divide por n, não por n-1 (corresponde exatamente ao GPT-2)
        variancia = x.var(dim=-1, keepdim=True, unbiased=False)
        x_normalizado = (x - media) / torch.sqrt(variancia + self.eps)
        return self.scale * x_normalizado + self.shift     # mesmo formato de x


class GELU(nn.Module):
    """Função de ativação GELU (aproximação via tanh utilizada no GPT-2, Passo 34)."""

    def forward(self, x):
        """Aplica a aproximação tanh da GELU elemento a elemento, preservando o formato de x."""
        # Esta é a "aproximação via tanh" da GELU — a versão exata usa a CDF Gaussiana
        return 0.5 * x * (
            1
            + torch.tanh(
                torch.sqrt(torch.tensor(2.0 / torch.pi))
                * (x + 0.044715 * torch.pow(x, 3))
            )
        )


class FeedForward(nn.Module):
    """Rede Feed-Forward por posição do GPT-2: expande 4x, aplica GELU e contrai de volta (Passo 35)."""

    def __init__(self, cfg, fator_expansao=FATOR_EXPANSAO):
        super().__init__()  # sempre chamar primeiro em qualquer subclasse de nn.Module
        emb_dim = cfg["emb_dim"]
        dim_oculta = fator_expansao * emb_dim                # 4 * 768 = 3072 no GPT-2 pequeno
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, dim_oculta),                  # expande: 768 -> 3072
            GELU(),                                          # pensa (não linearidade suave)
            nn.Linear(dim_oculta, emb_dim),                  # contrai: 3072 -> 768
        )

    def forward(self, x):                                    # x: (b, tokens, 768)
        """Processa cada token independentemente e devolve um tensor de mesmo formato (b, tokens, emb_dim)."""
        return self.layers(x)                                # (b, tokens, 768)


class TransformerBlock(nn.Module):
    """Um bloco Transformer completo (Pre-LN) do GPT-2: atenção + feed-forward com conexões residuais."""

    def __init__(self, cfg):
        super().__init__()  # sempre chamar primeiro em qualquer subclasse de nn.Module
        self.att = MultiHeadAttention(                       # do Passo 30
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff    = FeedForward(cfg)                        # do Passo 35
        self.norm1 = LayerNorm(cfg["emb_dim"])               # do Passo 33 (uma normalização por sub-bloco)
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])    # dropout aplicado antes da soma residual

    def forward(self, x):                                    # x: (b, tokens, emb_dim)
        """Executa os dois sub-blocos residuais (atenção e feed-forward), preservando o formato de x."""
        # ── sub-bloco 1: olhar ao redor (atenção multicabeças) ──
        shortcut = x                                         # guarda a entrada original para a conexão residual
        x = self.norm1(x)
        x = self.att(x)                                      # (b, tokens, emb_dim)
        x = self.drop_shortcut(x)
        x = x + shortcut                                     # residual: soma a entrada de volta (Passo 36)

        # ── sub-bloco 2: pensar sobre o contexto (feed-forward) ──
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)                                       # (b, tokens, emb_dim)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x                                             # mesmo formato com que entrou


def criar_bloco_transformer(cfg=GPT_CONFIG_124M, semente=None):
    """Instancia TransformerBlock a partir do dicionário de configuração `cfg`."""
    if semente is not None:
        torch.manual_seed(semente)
    return TransformerBlock(cfg)


def criar_entrada_exemplo(
    tamanho_lote=TAMANHO_LOTE,
    num_tokens=NUM_TOKENS,
    emb_dim=GPT_CONFIG_124M["emb_dim"],
    semente=None,
):
    """Gera um lote aleatório uniforme em [0, 1) de formato (tamanho_lote, num_tokens, emb_dim)."""
    if semente is not None:
        torch.manual_seed(semente)
    return torch.rand(tamanho_lote, num_tokens, emb_dim)     # (batch=2, tokens=4, emb=768)


def contar_parametros(modulo):
    """Soma a quantidade de elementos (numel) de todos os tensores de parâmetros de `modulo`."""
    # p.numel() = quantidade de elementos em um tensor de parâmetros; somar todos = total de parâmetros
    return sum(p.numel() for p in modulo.parameters())


def exibir_resultados(entrada, saida, bloco):
    """Exibe os formatos de entrada/saída (confirmando preservação) e o total de parâmetros do bloco."""
    total_parametros = contar_parametros(bloco)
    print("entrada:", tuple(entrada.shape))
    print(
        "saída  :",
        tuple(saida.shape),
        " <- mesmo formato, por isso podemos empilhar blocos indefinidamente",
    )
    print(f"\nparâmetros em um bloco: {total_parametros:,}")


def executar(cfg=None, semente=SEMENTE):
    """Instancia TransformerBlock(GPT_CONFIG_124M), executa sobre (2, 4, 768) e exibe formato e parâmetros."""
    config = dict(GPT_CONFIG_124M if cfg is None else cfg)
    if semente is not None:
        # Fixa a semente uma única vez antes da criação do bloco e da entrada, reproduzindo o notebook original
        torch.manual_seed(semente)

    bloco = criar_bloco_transformer(cfg=config)
    entrada = criar_entrada_exemplo(
        tamanho_lote=TAMANHO_LOTE,
        num_tokens=NUM_TOKENS,
        emb_dim=config["emb_dim"],
    )
    saida = bloco(entrada)                                   # (2, 4, 768) -> (2, 4, 768)

    exibir_resultados(entrada, saida, bloco)
    return config, bloco, entrada, saida


if __name__ == "__main__":
    executar()
