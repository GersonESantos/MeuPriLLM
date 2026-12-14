# ── Passo 39: Contagem de parâmetros, weight tying e memória do GPT-2 ─────────
# 1. Reaproveita todas as peças construídas nos passos anteriores para manter o
#    script autocontido: MultiHeadAttention (Passo 30), GPT_CONFIG_124M
#    (Passo 31), LayerNorm (Passo 33), GELU (Passo 34), FeedForward (Passo 35),
#    TransformerBlock (Passo 37) e GPTModel (Passo 38).
# 2. Instancia o modelo GPTModel(GPT_CONFIG_124M) com semente 123 e conta todos
#    os seus parâmetros treináveis via p.numel(), obtendo 163.009.536 pesos.
# 3. Explica a origem do famoso número "124M" ao descontar os 38.597.376 pesos
#    de out_head (weight tying com tok_emb -> 124.412.160), calcula o consumo
#    de memória em float32 (621,8 MB) e contextualiza a escala frente ao GPT-3.

import torch           # PyTorch: tensores, semente aleatória, arange, máscara triangular, softmax e GELU
import torch.nn as nn  # módulos neurais: nn.Module, nn.Embedding, nn.Dropout, nn.Sequential, nn.Linear e nn.Parameter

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

SEMENTE           = 123      # fixa o gerador aleatório para reproduzir a inicialização do modelo
EPSILON           = 1e-5     # constante de estabilidade numérica usada em LayerNorm (Passo 33)
FATOR_EXPANSAO    = 4        # fator de expansão da camada oculta de FeedForward (Passo 35: 768 -> 3072 -> 768)
BYTES_POR_FLOAT32 = 4        # cada parâmetro em precisão simples (float32) ocupa 4 bytes (32 bits)
BYTES_POR_MIB     = 1024**2  # 1 MiB = 1.048.576 bytes (mesma unidade exibida como MB no notebook original)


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
    """Um bloco Transformer completo (Pre-LN) do GPT-2: atenção + feed-forward com conexões residuais (Passo 37)."""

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


class GPTModel(nn.Module):
    """Arquitetura completa do GPT-2: embeddings + 12 blocos Transformer + LayerNorm final + cabeça de logits (Passo 38)."""

    def __init__(self, cfg):
        super().__init__()  # sempre chamar primeiro em qualquer subclasse de nn.Module
        self.tok_emb  = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])       # O QUE cada token é (Passo 18)
        self.pos_emb  = nn.Embedding(cfg["context_length"], cfg["emb_dim"])   # ONDE cada token está (Passo 18)
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        # *[...] desempacota a lista em argumentos separados: Sequential(bloco_0, bloco_1, ..., bloco_11)
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]          # a pilha completa (12 blocos)
        )

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head   = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)  # 768 -> 50.257 pontuações

    def forward(self, in_idx):                               # in_idx: (b, tokens) de IDs de tokens
        """Mapeia um lote de IDs de tokens (b, tokens) em logits (b, tokens, vocab_size)."""
        _, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)                                           # (b, tokens, emb_dim)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))      # (tokens, emb_dim)
        # NOTA: device=in_idx.device cria os índices de posição no mesmo dispositivo (CPU/GPU) da entrada

        x = self.drop_emb(tok_embeds + pos_embeds)           # (b, tokens, emb_dim) broadcasting soma as posições
        x = self.trf_blocks(x)                               # (b, tokens, emb_dim) atravessa todos os 12 blocos
        x = self.final_norm(x)                               # (b, tokens, emb_dim)
        return self.out_head(x)                              # (b, tokens, vocab_size) = logits


def criar_modelo_gpt(cfg=GPT_CONFIG_124M, semente=None):
    """Instancia GPTModel a partir do dicionário de configuração `cfg`."""
    if semente is not None:
        torch.manual_seed(semente)
    return GPTModel(cfg)


def contar_parametros(modulo):
    """Soma a quantidade de elementos (numel) de todos os tensores de parâmetros de `modulo`."""
    # p.numel() = quantidade de elementos em um tensor de parâmetros; somar todos = total de parâmetros
    return sum(p.numel() for p in modulo.parameters())


def contar_parametros_com_weight_tying(modelo):
    """Calcula o total de parâmetros descontando `out_head`, como no weight tying do artigo do GPT-2."""
    total_parametros = contar_parametros(modelo)
    # No artigo original do GPT-2, tok_emb e out_head compartilham a mesma matriz (50.257 x 768)
    parametros_saida = contar_parametros(modelo.out_head)
    return total_parametros - parametros_saida


def calcular_memoria_mb(total_parametros, bytes_por_parametro=BYTES_POR_FLOAT32):
    """Converte o total de parâmetros em consumo de memória (em MiB, exibido como MB) na precisão indicada."""
    return total_parametros * bytes_por_parametro / BYTES_POR_MIB


def exibir_resultados(total_parametros, parametros_compartilhados, memoria_mb):
    """Exibe a contagem total, a contagem com weight tying, a memória em float32 e a escala frente ao GPT-3."""
    print(f"Total de parâmetros: {total_parametros:,}")
    print(
        f"Com weight tying (como no artigo): {parametros_compartilhados:,}"
        "  <- eis o famoso '124M'"
    )
    print(
        f"\nMemória em float32: {memoria_mb:.1f} MB"
        f"    ({BYTES_POR_FLOAT32} bytes por número)"
    )
    print("\nPara ter noção de escala: o GPT-3 é ~1.400x maior que isto. Mesmo código. Mais dele.")


def executar(cfg=None, semente=SEMENTE):
    """Instancia GPTModel(GPT_CONFIG_124M), contabiliza parâmetros/memória e exibe o resumo no terminal."""
    config = dict(GPT_CONFIG_124M if cfg is None else cfg)
    modelo = criar_modelo_gpt(cfg=config, semente=semente)

    total_parametros = contar_parametros(modelo)
    parametros_compartilhados = contar_parametros_com_weight_tying(modelo)
    memoria_mb = calcular_memoria_mb(total_parametros)

    exibir_resultados(total_parametros, parametros_compartilhados, memoria_mb)
    return config, modelo, total_parametros, parametros_compartilhados, memoria_mb


if __name__ == "__main__":
    executar()
