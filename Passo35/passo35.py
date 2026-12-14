# ── Passo 35: Rede Feed-Forward (FeedForward) ───────────────────────────────
# 1. Reaproveita o dicionário de configuração GPT_CONFIG_124M (Passo 31) e a
#    função de ativação GELU (Passo 34) para manter o script autocontido.
# 2. Define a classe reutilizável FeedForward(nn.Module) com o padrão clássico
#    do GPT-2: Linear (expande 4x: 768 -> 3072) -> GELU -> Linear (contrai 4x:
#    3072 -> 768), preservando o formato do tensor de entrada para encaixar em
#    qualquer ponto do bloco Transformer.
# 3. Instancia FeedForward(GPT_CONFIG_124M), executa a passagem direta sobre um
#    lote aleatório (2, 3, 768) e exibe os formatos de entrada/saída e o total
#    de parâmetros treináveis de um único bloco Feed-Forward (4.722.432).

import torch           # PyTorch: tensores aleatórios, operações matemáticas (tanh, sqrt, pow) e pi
import torch.nn as nn  # módulos de redes neurais: nn.Module, nn.Sequential e nn.Linear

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

FATOR_EXPANSAO = 4  # expande cada token de emb_dim (768) para 4 * emb_dim (3072) na camada oculta
TAMANHO_LOTE   = 2  # quantidade de sequências no lote de demonstração (batch=2)
NUM_TOKENS     = 3  # quantidade de tokens por sequência no lote de demonstração (tokens=3)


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
    """Rede Feed-Forward por posição do GPT-2: expande 4x, aplica GELU e contrai de volta."""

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


def criar_feed_forward(cfg=GPT_CONFIG_124M, fator_expansao=FATOR_EXPANSAO, semente=None):
    """Instancia o módulo FeedForward a partir do dicionário de configuração `cfg`."""
    if semente is not None:
        torch.manual_seed(semente)
    return FeedForward(cfg, fator_expansao=fator_expansao)


def criar_entrada_exemplo(
    tamanho_lote=TAMANHO_LOTE,
    num_tokens=NUM_TOKENS,
    emb_dim=GPT_CONFIG_124M["emb_dim"],
    semente=None,
):
    """Gera um lote aleatório uniforme em [0, 1) de formato (tamanho_lote, num_tokens, emb_dim)."""
    if semente is not None:
        torch.manual_seed(semente)
    return torch.rand(tamanho_lote, num_tokens, emb_dim)     # (batch=2, tokens=3, emb=768)


def contar_parametros(modulo):
    """Soma a quantidade de elementos (numel) de todos os tensores de parâmetros de `modulo`."""
    # p.numel() = quantidade de elementos em um tensor de parâmetros; somar todos = total de parâmetros
    return sum(p.numel() for p in modulo.parameters())


def exibir_resultados(entrada, saida, ffn):
    """Imprime os formatos de entrada/saída (confirmando preservação) e o total de parâmetros do bloco."""
    total_parametros = contar_parametros(ffn)
    print(
        "entrada:",
        tuple(entrada.shape),
        " -> saída:",
        tuple(saida.shape),
        " (formato preservado)",
    )
    print(f"parâmetros em UM bloco feed-forward: {total_parametros:,}")


def executar(cfg=None, semente=None):
    """Instancia FeedForward(GPT_CONFIG_124M), executa sobre (2, 3, 768) e exibe formato e parâmetros."""
    config = dict(GPT_CONFIG_124M if cfg is None else cfg)
    ffn = criar_feed_forward(cfg=config, fator_expansao=FATOR_EXPANSAO, semente=semente)
    entrada = criar_entrada_exemplo(
        tamanho_lote=TAMANHO_LOTE,
        num_tokens=NUM_TOKENS,
        emb_dim=config["emb_dim"],
        semente=semente,
    )
    saida = ffn(entrada)  # (2, 3, 768) -> (2, 3, 3072) -> GELU -> (2, 3, 768)

    exibir_resultados(entrada, saida, ffn)
    return config, ffn, entrada, saida


if __name__ == "__main__":
    executar()
