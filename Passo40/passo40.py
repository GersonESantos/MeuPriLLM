# ── Passo 40: Geração de texto autoregressiva (decodificação gulosa) ─────────
# 1. Reaproveita todas as peças construídas nos passos anteriores para manter o
#    script autocontido: tokenizador BPE via tiktoken (Passo 13), embeddings de
#    token e de posição (Passo 18), MultiHeadAttention (Passo 30),
#    GPT_CONFIG_124M (Passo 31), LayerNorm (Passo 33), GELU (Passo 34),
#    FeedForward (Passo 35), TransformerBlock (Passo 37) e GPTModel (Passo 38).
# 2. Implementa generate_text_simple() — o laço autoregressivo em versão gulosa
#    (greedy), que a cada passo recorta o contexto, executa o modelo sem
#    gradientes (torch.no_grad), converte os logits da última posição em
#    probabilidades via softmax, escolhe o token de maior pontuação (argmax) e
#    o concatena à sequência de entrada.
# 3. Define os utilitários text_to_token_ids() e token_ids_to_text() para ir de
#    texto -> tensor (1, tokens) -> texto, coloca GPTModel(GPT_CONFIG_124M) em
#    modo model.eval() (desligando o dropout), gera 10 novos tokens a partir de
#    "Alice fell down the" e mostra por que um modelo recém-inicializado ainda
#    produz apenas texto sem sentido antes do treinamento.

import tiktoken        # tokenizador BPE oficial compatível com o GPT-2 (50.257 tokens, Passo 13)
import torch           # PyTorch: tensores, semente aleatória, no_grad, softmax, argmax, cat e GELU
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

SEMENTE                     = 123                     # fixa o gerador aleatório para reproduzir os pesos iniciais do modelo
EPSILON                     = 1e-5                    # constante de estabilidade numérica usada em LayerNorm (Passo 33)
FATOR_EXPANSAO              = 4                       # fator de expansão da camada oculta de FeedForward (Passo 35: 768 -> 3072 -> 768)
CODIFICACAO_BPE             = "gpt2"                  # vocabulário BPE oficial do GPT-2 no tiktoken (Passo 13)
TOKENS_ESPECIAIS_PERMITIDOS = {"<|endoftext|>"}       # tokens especiais liberados durante a codificação BPE
PROMPT_INICIAL              = "Alice fell down the"   # frase inicial usada para testar a geração antes do treinamento
MAX_NOVOS_TOKENS            = 10                      # quantidade de novos tokens gerados no laço autoregressivo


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


def generate_text_simple(model, idx, max_new_tokens, context_size):
    """Geração gulosa (greedy): a cada passo escolhe sempre o token de maior pontuação."""
    for _ in range(max_new_tokens):
        # Mantém apenas os últimos `context_size` tokens (limite máximo da janela de contexto do modelo)
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():                                # estamos prevendo, não aprendendo: dispensa gradientes
            logits = model(idx_cond)                         # (b, tokens, vocab_size)

        logits = logits[:, -1, :]                            # (b, vocab_size): apenas a ÚLTIMA posição prevê o próximo token
        probas = torch.softmax(logits, dim=-1)               # pontuações -> probabilidades (não estritamente necessário p/ argmax)
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)  # (b, 1): índice do token mais provável
        idx = torch.cat((idx, idx_next), dim=1)              # (b, tokens + 1): anexa o novo token e repete o laço
    return idx


def text_to_token_ids(text, tokenizer, allowed_special=TOKENS_ESPECIAIS_PERMITIDOS):
    """Converte uma string em tensor de IDs BPE no formato (1, tokens) esperado pelo modelo."""
    # .unsqueeze(0) adiciona o eixo de lote (batch): (tokens,) -> (1, tokens). Modelos sempre esperam um lote.
    encoded = tokenizer.encode(text, allowed_special=allowed_special)
    return torch.tensor(encoded).unsqueeze(0)


def token_ids_to_text(token_ids, tokenizer):
    """Converte um tensor de IDs (1, tokens) de volta para string legível."""
    # .squeeze(0) remove o eixo de lote novamente: (1, tokens) -> (tokens,)
    return tokenizer.decode(token_ids.squeeze(0).tolist())


def carregar_tokenizador(codificacao=CODIFICACAO_BPE):
    """Carrega o tokenizador BPE do GPT-2 (50.257 tokens) usando a biblioteca tiktoken."""
    return tiktoken.get_encoding(codificacao)


def criar_modelo_gpt(cfg=GPT_CONFIG_124M, semente=None):
    """Instancia GPTModel a partir do dicionário de configuração `cfg`."""
    if semente is not None:
        torch.manual_seed(semente)
    return GPTModel(cfg)


def exibir_resultados(texto_gerado):
    """Exibe o texto gerado pelo modelo não treinado e explica por que ele ainda não faz sentido."""
    print("🤖 Um modelo não treinado de 124M de parâmetros diz:\n")
    print("  ", texto_gerado)
    print("\nPuro absurdo — exatamente como deveria ser. Cada um daqueles 163 milhões")
    print("de parâmetros é, no momento, um número aleatório. Ele ainda não leu nada.")
    print("\nPróximo passo: ensiná-lo a ler.")


def executar(
    cfg=None,
    prompt=PROMPT_INICIAL,
    max_novos_tokens=MAX_NOVOS_TOKENS,
    semente=SEMENTE,
):
    """Instancia GPTModel(GPT_CONFIG_124M) em modo eval, gera novos tokens e exibe o resultado."""
    config = dict(GPT_CONFIG_124M if cfg is None else cfg)
    tokenizador = carregar_tokenizador()
    modelo = criar_modelo_gpt(cfg=config, semente=semente)

    modelo.eval()                                            # modo de avaliação: desliga dropout (saída determinística)
    ids_entrada = text_to_token_ids(prompt, tokenizador)
    ids_saida = generate_text_simple(
        model=modelo,
        idx=ids_entrada,
        max_new_tokens=max_novos_tokens,
        context_size=config["context_length"],
    )
    texto_gerado = token_ids_to_text(ids_saida, tokenizador)

    exibir_resultados(texto_gerado)
    return config, tokenizador, modelo, ids_entrada, ids_saida, texto_gerado


if __name__ == "__main__":
    executar()
