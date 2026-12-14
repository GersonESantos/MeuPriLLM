# ── Passo 44: Funções auxiliares de perda (calc_loss_batch e calc_loss_loader) ─
# 1. Reaproveita as peças dos passos anteriores para manter o script autocontido:
#    pick_device e free (Passo 02), carregamento/limpeza de Alice (Passo 04),
#    tokenizador BPE do GPT-2 via tiktoken (Passo 13), GPTDataset e
#    criar_dataloader (Passo 16), MultiHeadAttention (Passo 30),
#    GPT_CONFIG_124M (Passo 31), LayerNorm (Passo 33), GELU (Passo 34),
#    FeedForward (Passo 35), TransformerBlock (Passo 37), GPTModel (Passo 38) e
#    a divisão 90/10 treino/validação de Alice (Passo 43).
# 2. Implementa as duas funções auxiliares da célula do notebook:
#    - calc_loss_batch(): move um único lote (entradas e alvos) para `device`,
#      executa o modelo e calcula a perda de entropia cruzada achatada;
#    - calc_loss_loader(): percorre um DataLoader (por inteiro ou nos primeiros
#      `num_batches` lotes), acumula a perda de cada lote via `.item()` e devolve
#      a média em float Python (ou `nan` quando o DataLoader está vazio).
# 3. Valida ambas as funções sobre os DataLoaders de treino e validação de Alice
#    com um GPTModel não treinado (context_length=256), exibindo a perda de 1
#    lote, a perda média nos primeiros lotes de treino e validação, a perplexidade
#    correspondente e o caso de borda de um DataLoader vazio (`nan`), liberando a
#    memória do modelo ao final via free().

import gc                                         # coletor de lixo do Python para liberar memória (Passo 02)
import math                                       # exp (perplexidade) e isnan (verificação do DataLoader vazio)
import os                                         # manipulação de arquivos e caminhos no sistema
import re                                         # expressões regulares para limpeza do texto do Projeto Gutenberg
import ssl                                        # contexto TLS/SSL para conexões HTTPS seguras
import urllib.request                             # download de arquivos a partir de uma URL
import tiktoken                                   # tokenizador BPE oficial compatível com o GPT-2 (50.257 tokens, Passo 13)
import torch                                      # PyTorch: tensores, semente aleatória, no_grad, softmax e máscara causal
import torch.nn as nn                             # módulos neurais: nn.Module, nn.Embedding, nn.Dropout, nn.Sequential, nn.Linear, nn.Parameter
import torch.nn.functional                        # torch.nn.functional.cross_entropy
from torch.utils.data import DataLoader, Dataset  # abstrações padrão do PyTorch para datasets e lotes (Passo 16)

DIRETORIO_BASE              = os.path.dirname(os.path.abspath(__file__))
URL_ALICE                   = "https://www.gutenberg.org/files/11/11-0.txt"
ARQUIVO_ALICE               = "alice.txt"
CODIFICACAO_BPE             = "gpt2"             # vocabulário BPE oficial do GPT-2 no tiktoken (Passo 13)
TOKENS_ESPECIAIS_PERMITIDOS = {"<|endoftext|>"}  # tokens especiais liberados durante a codificação BPE (Passo 16)
PROPORCAO_TREINO            = 0.90               # 90% iniciais para treinar; 10% finais retidos para validação (Passo 43)

# Mesmo dicionário de hiperparâmetros do GPT-2 pequeno definido no Passo 31,
# ajustando context_length para 256 tokens para avaliação/treino rápidos sobre Alice
GPT_CONFIG_124M = {
    "vocab_size":     50257,   # quantos tokens diferentes existem (BPE do GPT-2, Passo 13)
    "context_length": 256,     # janela de contexto compacta (256 tokens) para treino/avaliação em Alice
    "emb_dim":        768,     # quantidade de números por token em toda a arquitetura
    "n_heads":        12,      # cabeças de atenção por bloco Transformer (Passo 30)
    "n_layers":       12,      # quantos blocos Transformer são empilhados em sequência
    "drop_rate":      0.1,     # probabilidade de dropout durante o treinamento (Passo 29)
    "qkv_bias":       False,   # adicionar termos de viés às projeções Q/K/V?
}

SEMENTE             = 123   # fixa o gerador aleatório para reproduzir pesos e resultados entre execuções
EPSILON             = 1e-5  # constante de estabilidade numérica usada em LayerNorm (Passo 33)
FATOR_EXPANSAO      = 4     # fator de expansão da camada oculta de FeedForward (Passo 35: 768 -> 3072 -> 768)
TAMANHO_LOTE        = 2     # 2 sequências por lote (batch_size=2)
NUM_LOTES_AVALIACAO = 2     # quantos lotes avaliar em calc_loss_loader na demonstração rápida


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


def criar_contexto_ssl():
    """Cria um contexto SSL usando os certificados nativos do sistema operacional (Passo 04)."""
    # Em redes com proxy ou antivírus, o OpenSSL padrão do Python pode rejeitar a cadeia;
    # o `truststore` mantém a verificação SSL ativa usando o repositório nativo do SO.
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        try:
            from pip._vendor import truststore
            return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        except ImportError:
            return ssl.create_default_context()


def baixar_livro(url, caminho):
    """Baixa um arquivo uma única vez e guarda em cache no disco. Pula se já existir (Passo 04)."""
    if os.path.exists(caminho):
        return
    # Alguns sites bloqueiam requisições sem User-Agent identificado
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60, context=criar_contexto_ssl()) as resposta:
        dados = resposta.read()
    with open(caminho, "wb") as arquivo:
        arquivo.write(dados)
    print(f"baixado -> {caminho}")


def limpar_gutenberg(texto_bruto):
    """Remove os avisos legais do Projeto Gutenberg e devolve apenas o texto da história (Passo 04)."""
    # A história fica entre dois marcadores fixos.
    # re.S permite que '.' case com quebras de linha (alguns livros quebram o marcador em 2 linhas).
    inicio = re.search(r"\*\*\* START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", texto_bruto, re.S)
    fim    = re.search(r"\*\*\* END OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*",   texto_bruto, re.S)
    corpo  = texto_bruto[inicio.end():fim.start()] if (inicio and fim) else texto_bruto

    # ── Normalização de quebras de linha e limpeza do sumário ───────────────
    corpo = corpo.replace("\r\n", "\n")        # quebras de linha do Windows -> Unix
    corpo = re.sub(r"\n{3,}", "\n\n", corpo)   # reduz sequências de 3+ linhas vazias para 1 linha vazia
    # Remove linhas de sumário com recuo, como "  IV.  Title" ou " CHAPTER I.  Title"
    corpo = re.sub(r"^[ \t]+((CHAPTER\s+)?[IVXL]+\.)[ \t]+\S.*$\n?", "", corpo, flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", corpo).strip()


def carregar_alice(diretorio=DIRETORIO_BASE):
    """Carrega e limpa o texto de Alice, reaproveitando o arquivo local ou dos passos anteriores."""
    candidatos = [os.path.join(diretorio, ARQUIVO_ALICE)] + [
        os.path.normpath(os.path.join(diretorio, "..", f"Passo{n:02d}", ARQUIVO_ALICE))
        for n in range(43, 3, -1)
    ]

    caminho = next((c for c in candidatos if os.path.exists(c)), None)
    if caminho is None:
        caminho = candidatos[0]
        baixar_livro(URL_ALICE, caminho)

    with open(caminho, "r", encoding="utf-8-sig") as f:
        return limpar_gutenberg(f.read())


def carregar_tokenizador(codificacao=CODIFICACAO_BPE):
    """Carrega o tokenizador BPE do GPT-2 (50.257 tokens) usando a biblioteca tiktoken (Passo 13)."""
    return tiktoken.get_encoding(codificacao)


def dividir_treino_validacao(texto, proporcao_treino=PROPORCAO_TREINO):
    """Fatia o texto por caracteres em conjunto de treino (início) e validação (final) (Passo 43)."""
    indice_corte = int(proporcao_treino * len(texto))
    dados_treino, dados_validacao = texto[:indice_corte], texto[indice_corte:]
    return dados_treino, dados_validacao, indice_corte


class GPTDataset(Dataset):
    """Desliza uma janela sobre o texto; cada item é um par (bloco_entrada, bloco_alvo) (Passo 16)."""

    def __init__(self, texto, tokenizador, max_length, stride):
        self.input_ids, self.target_ids = [], []
        token_ids = tokenizador.encode(texto, allowed_special=TOKENS_ESPECIAIS_PERMITIDOS)
        assert len(token_ids) > max_length, "o texto é menor que a janela de contexto"

        # range(inicio, fim, passo): i avança `stride` tokens a cada iteração
        for i in range(0, len(token_ids) - max_length, stride):
            self.input_ids.append(torch.tensor(token_ids[i:i + max_length]))           # formato (max_length,)
            self.target_ids.append(torch.tensor(token_ids[i + 1:i + max_length + 1]))  # mesmo bloco, deslocado em 1

    def __len__(self):
        """Retorna quantas janelas existem no dataset (o DataLoader consulta este método)."""
        return len(self.input_ids)

    def __getitem__(self, idx):
        """Retorna o par (entrada, alvo) correspondente à janela de índice idx."""
        return self.input_ids[idx], self.target_ids[idx]


def criar_dataloader(
    texto,
    batch_size=TAMANHO_LOTE,
    max_length=256,
    stride=256,
    shuffle=True,
    drop_last=True,
    num_workers=0,
    tokenizador=None,
):
    """Constrói um GPTDataset sobre o texto e o envolve em um DataLoader do PyTorch (Passo 16)."""
    if tokenizador is None:
        tokenizador = carregar_tokenizador()
    dataset = GPTDataset(texto, tokenizador, max_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,    # quantas janelas compõem cada batch
        shuffle=shuffle,          # ordem aleatória a cada época (ou determinística quando False)
        drop_last=drop_last,      # descarta o último batch caso fique incompleto
        num_workers=num_workers,
    )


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


def calc_loss_batch(input_batch, target_batch, model, device):
    """Move um lote (entradas e alvos) para `device`, calcula os logits e devolve a entropia cruzada."""
    # Modelo e dados de entrada precisam viver no mesmo dispositivo (CPU ou GPU)
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)                                               # (b, tokens, vocab)
    # Achata (b, tokens, vocab) -> (b*tokens, vocab) e (b, tokens) -> (b*tokens,) para cross_entropy
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())


def calc_loss_loader(data_loader, model, device, num_batches=None):
    """Calcula a perda média nos primeiros `num_batches` lotes (ou em todos os lotes do DataLoader)."""
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan")
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    for i, (inp, tgt) in enumerate(data_loader):
        if i >= num_batches:
            break
        # .item() converte o tensor escalar em float Python puro, liberando o grafo de autograd
        total_loss += calc_loss_batch(inp, tgt, model, device).item()
    return total_loss / num_batches


def criar_modelo_gpt(cfg=GPT_CONFIG_124M, semente=None, dispositivo=None):
    """Instancia GPTModel a partir de `cfg` e opcionalmente o move para `dispositivo`."""
    if semente is not None:
        torch.manual_seed(semente)
    modelo = GPTModel(cfg)
    if dispositivo is not None:
        modelo.to(dispositivo)
    return modelo


def criar_loaders_alice(
    dados_treino,
    dados_validacao,
    tokenizador,
    context_length=GPT_CONFIG_124M["context_length"],
    batch_size=TAMANHO_LOTE,
):
    """Cria train_loader e val_loader sobre as fatias 90/10 de Alice (janelas sem sobreposição)."""
    train_loader = criar_dataloader(
        dados_treino,
        batch_size=batch_size,
        max_length=context_length,
        stride=context_length,
        drop_last=True,
        shuffle=False,   # determinístico nesta verificação para comparar 1 lote com calc_loss_loader
        num_workers=0,
        tokenizador=tokenizador,
    )
    val_loader = criar_dataloader(
        dados_validacao,
        batch_size=batch_size,
        max_length=context_length,
        stride=context_length,
        drop_last=False,
        shuffle=False,
        num_workers=0,
        tokenizador=tokenizador,
    )
    return train_loader, val_loader


def exibir_resultados(
    dispositivo,
    train_loader,
    val_loader,
    formato_lote,
    perda_primeiro_lote,
    perda_treino_1_lote,
    perda_treino,
    perda_validacao,
    perda_loader_vazio,
    num_lotes_avaliacao,
):
    """Exibe os diagnósticos de calc_loss_batch e calc_loss_loader sobre Alice."""
    print(f"Dispositivo ativo:               {dispositivo}")
    print(f"Lotes no train_loader:           {len(train_loader)}  (formato do 1º lote: {formato_lote})")
    print(f"Lotes no val_loader:             {len(val_loader)}")
    print()
    print(f"calc_loss_batch (1º lote treino):               {perda_primeiro_lote:.4f}")
    print(f"calc_loss_loader (treino, num_batches=1):       {perda_treino_1_lote:.4f}")
    print(
        f"calc_loss_loader (treino, num_batches={num_lotes_avaliacao}):       "
        f"{perda_treino:.4f}  (perplexidade: {math.exp(perda_treino):,.0f})"
    )
    print(
        f"calc_loss_loader (validação, num_batches={num_lotes_avaliacao}):    "
        f"{perda_validacao:.4f}  (perplexidade: {math.exp(perda_validacao):,.0f})"
    )
    print(f"calc_loss_loader (DataLoader vazio):            {perda_loader_vazio}  (isnan={math.isnan(perda_loader_vazio)})")


def executar(
    cfg=None,
    proporcao_treino=PROPORCAO_TREINO,
    batch_size=TAMANHO_LOTE,
    num_lotes_avaliacao=NUM_LOTES_AVALIACAO,
    semente=SEMENTE,
    diretorio=DIRETORIO_BASE,
):
    """Carrega Alice (90/10), cria os DataLoaders e valida calc_loss_batch e calc_loss_loader."""
    config = dict(GPT_CONFIG_124M if cfg is None else cfg)
    dispositivo = pick_device()

    alice = carregar_alice(diretorio=diretorio)
    bpe = carregar_tokenizador()
    dados_treino, dados_validacao, _ = dividir_treino_validacao(
        alice,
        proporcao_treino=proporcao_treino,
    )
    train_loader, val_loader = criar_loaders_alice(
        dados_treino=dados_treino,
        dados_validacao=dados_validacao,
        tokenizador=bpe,
        context_length=config["context_length"],
        batch_size=batch_size,
    )

    modelo = criar_modelo_gpt(cfg=config, semente=semente, dispositivo=dispositivo)
    modelo.eval()  # desliga o dropout para avaliação determinística da perda

    primeiro_inp, primeiro_tgt = next(iter(train_loader))
    with torch.no_grad():  # apenas avaliando: dispensa armazenamento do grafo de gradientes
        perda_primeiro_lote = calc_loss_batch(primeiro_inp, primeiro_tgt, modelo, dispositivo).item()
        perda_treino_1_lote = calc_loss_loader(train_loader, modelo, dispositivo, num_batches=1)
        perda_treino = calc_loss_loader(
            train_loader, modelo, dispositivo, num_batches=num_lotes_avaliacao
        )
        perda_validacao = calc_loss_loader(
            val_loader, modelo, dispositivo, num_batches=num_lotes_avaliacao
        )
        loader_vazio = DataLoader([])
        perda_loader_vazio = calc_loss_loader(loader_vazio, modelo, dispositivo)

    exibir_resultados(
        dispositivo=dispositivo,
        train_loader=train_loader,
        val_loader=val_loader,
        formato_lote=tuple(primeiro_inp.shape),
        perda_primeiro_lote=perda_primeiro_lote,
        perda_treino_1_lote=perda_treino_1_lote,
        perda_treino=perda_treino,
        perda_validacao=perda_validacao,
        perda_loader_vazio=perda_loader_vazio,
        num_lotes_avaliacao=num_lotes_avaliacao,
    )

    # Libera os pesos do modelo de validação da memória antes de encerrar
    del modelo
    free(dispositivo=dispositivo)

    return (
        config,
        dispositivo,
        train_loader,
        val_loader,
        perda_primeiro_lote,
        perda_treino,
        perda_validacao,
        perda_loader_vazio,
    )


if __name__ == "__main__":
    executar()



def criar_modelo_gpt(cfg=GPT_CONFIG_124M, semente=None, dispositivo=None):
    """Instancia GPTModel a partir de `cfg` e opcionalmente o move para `dispositivo`."""
    if semente is not None:
        torch.manual_seed(semente)
    modelo = GPTModel(cfg)
    if dispositivo is not None:
        modelo.to(dispositivo)
    return modelo


def criar_loaders_alice(
    dados_treino,
    dados_validacao,
    tokenizador,
    context_length=GPT_CONFIG_124M["context_length"],
    batch_size=TAMANHO_LOTE,
):
    """Cria train_loader e val_loader sobre as fatias 90/10 de Alice (janelas sem sobreposição)."""
    train_loader = criar_dataloader(
        dados_treino,
        batch_size=batch_size,
        max_length=context_length,
        stride=context_length,
        drop_last=True,
        shuffle=False,   # determinístico nesta verificação para comparar 1 lote com calc_loss_loader
        num_workers=0,
        tokenizador=tokenizador,
    )
    val_loader = criar_dataloader(
        dados_validacao,
        batch_size=batch_size,
        max_length=context_length,
        stride=context_length,
        drop_last=False,
        shuffle=False,
        num_workers=0,
        tokenizador=tokenizador,
    )
    return train_loader, val_loader


def exibir_resultados(
    dispositivo,
    train_loader,
    val_loader,
    formato_lote,
    perda_primeiro_lote,
    perda_treino_1_lote,
    perda_treino,
    perda_validacao,
    perda_loader_vazio,
    num_lotes_avaliacao,
):
    """Exibe os diagnósticos de calc_loss_batch e calc_loss_loader sobre Alice."""
    print(f"Dispositivo ativo:               {dispositivo}")
    print(f"Lotes no train_loader:           {len(train_loader)}  (formato do 1º lote: {formato_lote})")
    print(f"Lotes no val_loader:             {len(val_loader)}")
    print()
    print(f"calc_loss_batch (1º lote treino):               {perda_primeiro_lote:.4f}")
    print(f"calc_loss_loader (treino, num_batches=1):       {perda_treino_1_lote:.4f}")
    print(
        f"calc_loss_loader (treino, num_batches={num_lotes_avaliacao}):       "
        f"{perda_treino:.4f}  (perplexidade: {math.exp(perda_treino):,.0f})"
    )
    print(
        f"calc_loss_loader (validação, num_batches={num_lotes_avaliacao}):    "
        f"{perda_validacao:.4f}  (perplexidade: {math.exp(perda_validacao):,.0f})"
    )
    print(f"calc_loss_loader (DataLoader vazio):            {perda_loader_vazio}  (isnan={math.isnan(perda_loader_vazio)})")


def executar(
    cfg=None,
    proporcao_treino=PROPORCAO_TREINO,
    batch_size=TAMANHO_LOTE,
    num_lotes_avaliacao=NUM_LOTES_AVALIACAO,
    semente=SEMENTE,
    diretorio=DIRETORIO_BASE,
):
    """Carrega Alice (90/10), cria os DataLoaders e valida calc_loss_batch e calc_loss_loader."""
    config = dict(GPT_CONFIG_124M if cfg is None else cfg)
    dispositivo = pick_device()

    alice = carregar_alice(diretorio=diretorio)
    bpe = carregar_tokenizador()
    dados_treino, dados_validacao, _ = dividir_treino_validacao(
        alice,
        proporcao_treino=proporcao_treino,
    )
    train_loader, val_loader = criar_loaders_alice(
        dados_treino=dados_treino,
        dados_validacao=dados_validacao,
        tokenizador=bpe,
        context_length=config["context_length"],
        batch_size=batch_size,
    )

    modelo = criar_modelo_gpt(cfg=config, semente=semente, dispositivo=dispositivo)
    modelo.eval()  # desliga o dropout para avaliação determinística da perda

    primeiro_inp, primeiro_tgt = next(iter(train_loader))
    with torch.no_grad():  # apenas avaliando: dispensa armazenamento do grafo de gradientes
        perda_primeiro_lote = calc_loss_batch(primeiro_inp, primeiro_tgt, modelo, dispositivo).item()
        perda_treino_1_lote = calc_loss_loader(train_loader, modelo, dispositivo, num_batches=1)
        perda_treino = calc_loss_loader(
            train_loader, modelo, dispositivo, num_batches=num_lotes_avaliacao
        )
        perda_validacao = calc_loss_loader(
            val_loader, modelo, dispositivo, num_batches=num_lotes_avaliacao
        )
        loader_vazio = DataLoader([])
        perda_loader_vazio = calc_loss_loader(loader_vazio, modelo, dispositivo)

    exibir_resultados(
        dispositivo=dispositivo,
        train_loader=train_loader,
        val_loader=val_loader,
        formato_lote=tuple(primeiro_inp.shape),
        perda_primeiro_lote=perda_primeiro_lote,
        perda_treino_1_lote=perda_treino_1_lote,
        perda_treino=perda_treino,
        perda_validacao=perda_validacao,
        perda_loader_vazio=perda_loader_vazio,
        num_lotes_avaliacao=num_lotes_avaliacao,
    )

    # Libera os pesos do modelo de validação da memória antes de encerrar
    del modelo
    free(dispositivo=dispositivo)

    return (
        config,
        dispositivo,
        train_loader,
        val_loader,
        perda_primeiro_lote,
        perda_treino,
        perda_validacao,
        perda_loader_vazio,
    )


if __name__ == "__main__":
    executar()