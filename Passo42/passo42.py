# ── Passo 42: Perda de entropia cruzada (cross-entropy), perplexidade e limpeza ─
# 1. Reaproveita as peças dos passos anteriores para manter o script autocontido:
#    pick_device e free (Passo 02), MultiHeadAttention (Passo 30),
#    GPT_CONFIG_124M (Passo 31), LayerNorm (Passo 33), GELU (Passo 34),
#    FeedForward (Passo 35), TransformerBlock (Passo 37), GPTModel (Passo 38) e
#    o lote de entradas/alvos com extração de probabilidades-alvo (Passo 41).
# 2. Calcula a perda de entropia cruzada à mão (-log(p).mean()) sobre as 6
#    probabilidades-alvo e compara o resultado com torch.nn.functional.cross_entropy
#    aplicada diretamente aos logits achatados (6, 50257) e alvos (6,), mostrando
#    que ambos concordam.
# 3. Converte a perda em perplexidade (e^perda) para interpretar a confusão do
#    modelo não treinado frente ao tamanho do vocabulário (50.257) e, ao final,
#    libera da memória o modelo de demonstração de 163M de parâmetros via free().

import gc                          # coletor de lixo do Python para liberar memória (Passo 02)
import torch                       # PyTorch: tensores, semente aleatória, no_grad, softmax, log, exp
import torch.nn as nn              # módulos neurais: nn.Module, nn.Embedding, nn.Dropout, nn.Sequential, nn.Linear, nn.Parameter
import torch.nn.functional as F    # funções sem estado, como F.cross_entropy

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

SEMENTE        = 123   # fixa o gerador aleatório para reproduzir exatamente os pesos do Passo 41
EPSILON        = 1e-5  # constante de estabilidade numérica usada em LayerNorm (Passo 33)
FATOR_EXPANSAO = 4     # fator de expansão da camada oculta de FeedForward (Passo 35: 768 -> 3072 -> 768)

# Mesmas duas entradas de 3 tokens e alvos deslocados em +1 usados no Passo 41
IDS_ENTRADAS = [
    [44484, 3214,  866],  # "Alice fell down"
    [  464, 4627,  367],  # "The Mad H"
]
IDS_ALVOS = [
    [ 3214,  866,  262],  # " fell down the"
    [ 4627,  367, 1436],  # " Mad H atter"
]

# Nomes de objetos pesados do modelo de demonstração que podem existir no escopo global
NOMES_OBJETOS_DEMO = ("model", "modelo", "logits", "probas", "block", "ffn")


def pick_device():
    """Retorna o melhor dispositivo disponível: 'cuda' (NVIDIA), 'mps' (Apple) ou 'cpu' (Passo 02)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        major, minor = map(int, torch.__version__.split(".")[:2])
        if (major, minor) >= (2, 9):  # versões antigas de MPS têm instabilidades numéricas
            return torch.device("mps")
    return torch.device("cpu")


def free(dispositivo=None):
    """Chame após remover referências a modelos grandes para devolver memória ao sistema/GPU (Passo 02)."""
    gc.collect()  # Python: libera objetos sem referência
    if dispositivo is None:
        dispositivo = pick_device()
    if dispositivo.type == "cuda":
        torch.cuda.empty_cache()  # GPU NVIDIA: devolve memória em cache
    elif dispositivo.type == "mps":
        torch.mps.empty_cache()   # GPU Apple: devolve memória em cache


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


def criar_lote_entradas_alvos(ids_entradas=IDS_ENTRADAS, ids_alvos=IDS_ALVOS):
    """Converte as listas de IDs de entrada e de alvo em tensores inteiros (b, tokens)."""
    entradas = torch.tensor(ids_entradas)
    alvos = torch.tensor(ids_alvos)
    return entradas, alvos


def calcular_probabilidades(modelo, entradas):
    """Executa o modelo sem gradientes e aplica softmax no eixo do vocabulário (Passo 41)."""
    with torch.no_grad():                                    # apenas avaliando: dispensa grafo de gradientes
        logits = modelo(entradas)                            # (2, 3, 50257)
    probas = torch.softmax(logits, dim=-1)                   # (2, 3, 50257): cada linha de 50.257 soma 1
    return logits, probas


def extrair_probabilidades_alvo(probas, alvos):
    """Extrai, via indexação avançada, a probabilidade atribuída ao token-alvo em cada posição (Passo 41)."""
    posicoes = list(range(alvos.shape[1]))
    probas_alvo_1 = probas[0, posicoes, alvos[0]]
    probas_alvo_2 = probas[1, posicoes, alvos[1]]
    return probas_alvo_1, probas_alvo_2


def calcular_perda_manual(probas_alvo_1, probas_alvo_2):
    """Calcula a entropia cruzada à mão: concatena as probabilidades-alvo, aplica log, nega e faz a média."""
    log_probas = torch.log(torch.cat((probas_alvo_1, probas_alvo_2)))  # cat junta as duas listas -> 6 números
    return -log_probas.mean()


def calcular_perda_cross_entropy(logits, alvos):
    """Calcula a entropia cruzada em uma chamada via torch.nn.functional.cross_entropy."""
    # O PyTorch espera logits 2-D (linhas, vocab) e alvos 1-D, portanto achatamos lote e tokens:
    #   logits.flatten(0, 1) mescla os eixos 0 e 1: (2, 3, 50257) -> (6, 50257)
    #   alvos.flatten()      -> (6,)
    return F.cross_entropy(logits.flatten(0, 1), alvos.flatten())


def calcular_perplexidade(perda):
    """Converte a perda em perplexidade (e^perda), expressando a confusão do modelo em número de opções."""
    return torch.exp(perda)


def liberar_modelo_demo(nomes=NOMES_OBJETOS_DEMO, dispositivo=None):
    """Remove variáveis globais do modelo de demonstração (se existirem) e chama free() para recuperar ~650 MB."""
    for nome in nomes:
        globals().pop(nome, None)                            # remove a variável do escopo global, se existir
    free(dispositivo=dispositivo)


def exibir_resultados(
    perda_manual,
    perda_torch,
    perplexidade,
    vocab_size=GPT_CONFIG_124M["vocab_size"],
):
    """Exibe a perda manual, a perda via cross_entropy e a interpretação da perplexidade."""
    print("perda, calculada à mão:", perda_manual.item())
    print("perda, via cross_entropy:", perda_torch.item())
    print(f"\nperplexidade: {perplexidade.item():,.0f}")

    print("\nPERPLEXIDADE é a perda em formato legível: 'o modelo está tão confuso como se")
    print("estivesse escolhendo uniformemente ao acaso entre essa quantidade de opções.'")
    print(f"\nUm chute puramente aleatório seria {vocab_size:,} (o vocabulário inteiro). Estamos PIOR")
    print("do que isso, porque o modelo não é uniforme — ele erra com confiança.")
    print("Um modelo bem treinado chega perto de 20.")


def executar(
    cfg=None,
    ids_entradas=IDS_ENTRADAS,
    ids_alvos=IDS_ALVOS,
    semente=SEMENTE,
):
    """Calcula a perda manual e via cross_entropy, converte em perplexidade e libera o modelo de 163M."""
    config = dict(GPT_CONFIG_124M if cfg is None else cfg)
    modelo = criar_modelo_gpt(cfg=config, semente=semente)
    modelo.eval()                                            # modo de avaliação: desliga dropout (saída determinística)

    entradas, alvos = criar_lote_entradas_alvos(ids_entradas=ids_entradas, ids_alvos=ids_alvos)
    logits, probas = calcular_probabilidades(modelo, entradas)
    probas_alvo_1, probas_alvo_2 = extrair_probabilidades_alvo(probas, alvos)

    perda_manual = calcular_perda_manual(probas_alvo_1, probas_alvo_2)
    perda_torch = calcular_perda_cross_entropy(logits, alvos)
    perplexidade = calcular_perplexidade(perda_torch)

    exibir_resultados(
        perda_manual=perda_manual,
        perda_torch=perda_torch,
        perplexidade=perplexidade,
        vocab_size=config["vocab_size"],
    )

    # O modelo aleatório de 163M da etapa anterior cumpriu seu papel. Recupera seus ~650 MB.
    del modelo, logits, probas
    liberar_modelo_demo()
    print("\n💾 modelo de demonstração de 163M não treinado liberado da memória")

    return config, entradas, alvos, probas_alvo_1, probas_alvo_2, perda_manual, perda_torch, perplexidade


if __name__ == "__main__":
    executar()
