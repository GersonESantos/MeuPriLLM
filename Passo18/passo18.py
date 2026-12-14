# ── Passo 18: Embeddings de token + embeddings de posição ────────────────────
# 1. Carrega e limpa o texto completo de Alice (reaproveitando o cache dos passos anteriores)
#    e prepara um DataLoader com batches de 8 sequências de 4 tokens sem sobreposição.
# 2. Cria as duas tabelas de embeddings na escala do vocabulário real do GPT-2:
#    - embeddings de token:   50.257 x 256 (um vetor por ID do vocabulário BPE);
#    - embeddings de posição:      4 x 256 (um vetor por posição na janela de contexto).
# 3. Passa o primeiro batch pelas duas tabelas e soma os resultados usando broadcasting do PyTorch.
# 4. Exibe os formatos (shapes) em cada etapa até o tensor (8, 4, 256) que entra no modelo.

import os                              # manipulação de arquivos e caminhos no sistema
import re                              # expressões regulares para limpeza do texto do Projeto Gutenberg
import ssl                             # contexto TLS/SSL para conexões HTTPS seguras
import urllib.request                  # download de arquivos a partir de uma URL
import tiktoken                        # tokenizador BPE oficial compatível com o GPT-2 (OpenAI)
import torch                           # PyTorch: tensores e camadas neurais (torch.nn.Embedding)
from torch.utils.data import DataLoader, Dataset  # abstrações padrão do PyTorch para dados e batches

DIRETORIO_BASE              = os.path.dirname(os.path.abspath(__file__))
URL_ALICE                   = "https://www.gutenberg.org/files/11/11-0.txt"
ARQUIVO_ALICE               = "alice.txt"
CODIFICACAO_BPE             = "gpt2"
TOKENS_ESPECIAIS_PERMITIDOS = {"<|endoftext|>"}

TAMANHO_VOCABULARIO = 50257               # vocabulário BPE real do GPT-2 (linhas da tabela de tokens)
DIMENSAO_EMBEDDING  = 256                 # quantos números representam cada token e cada posição
COMPRIMENTO_MAXIMO  = 4                   # quantos tokens cada sequência contém (janela de contexto)
TAMANHO_BATCH       = 8                   # quantas sequências (janelas) vão juntas em cada batch
PASSO_JANELA        = COMPRIMENTO_MAXIMO  # stride == max_length: janelas lado a lado, sem sobreposição


def criar_contexto_ssl():
    """Cria um contexto SSL usando os certificados nativos do sistema operacional."""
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
    """Baixa um arquivo uma única vez e guarda em cache no disco. Pula se já existir."""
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
    """Remove os avisos legais do Projeto Gutenberg e devolve apenas o texto da história."""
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
        for n in range(17, 3, -1)
    ]

    caminho = next((c for c in candidatos if os.path.exists(c)), None)
    if caminho is None:
        caminho = candidatos[0]
        baixar_livro(URL_ALICE, caminho)

    with open(caminho, "r", encoding="utf-8-sig") as f:
        return limpar_gutenberg(f.read())


def carregar_tokenizador(codificacao=CODIFICACAO_BPE):
    """Carrega o tokenizador BPE do GPT-2 (50.257 tokens) usando a biblioteca tiktoken."""
    return tiktoken.get_encoding(codificacao)


class GPTDataset(Dataset):
    """Desliza uma janela sobre o texto; cada item é um par (bloco_entrada, bloco_alvo)."""

    def __init__(self, texto, tokenizador, max_length, stride):
        self.input_ids, self.target_ids = [], []
        token_ids = tokenizador.encode(texto, allowed_special=TOKENS_ESPECIAIS_PERMITIDOS)
        assert len(token_ids) > max_length, "o texto é menor que a janela de contexto"

        # range(inicio, fim, passo): i avança `stride` tokens a cada iteração
        for i in range(0, len(token_ids) - max_length, stride):
            self.input_ids.append(torch.tensor(token_ids[i:i + max_length]))          # formato (max_length,)
            self.target_ids.append(torch.tensor(token_ids[i + 1:i + max_length + 1])) # mesmo bloco, deslocado em 1

    def __len__(self):
        """Retorna quantas janelas existem no dataset (o DataLoader consulta este método)."""
        return len(self.input_ids)

    def __getitem__(self, idx):
        """Retorna o par (entrada, alvo) correspondente à janela de índice idx."""
        return self.input_ids[idx], self.target_ids[idx]


def criar_dataloader(
    texto,
    batch_size=4,
    max_length=256,
    stride=128,
    shuffle=True,
    drop_last=True,
    num_workers=0,
    tokenizador=None,
):
    """Constrói um GPTDataset sobre o texto e o envolve em um DataLoader do PyTorch."""
    if tokenizador is None:
        tokenizador = carregar_tokenizador()
    dataset = GPTDataset(texto, tokenizador, max_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,    # quantas janelas compõem cada batch
        shuffle=shuffle,          # ordem aleatória a cada época (ideal para treinamento)
        drop_last=drop_last,      # descarta o último batch caso fique incompleto
        num_workers=num_workers,
    )


def criar_camadas_embedding(
    tamanho_vocabulario=TAMANHO_VOCABULARIO,
    dimensao_embedding=DIMENSAO_EMBEDDING,
    comprimento_maximo=COMPRIMENTO_MAXIMO,
):
    """Cria as tabelas de embeddings de token (vocab x dim) e de posição (max_length x dim)."""
    camada_embedding_token   = torch.nn.Embedding(tamanho_vocabulario, dimensao_embedding)  # tabela: 50257 x 256
    camada_embedding_posicao = torch.nn.Embedding(comprimento_maximo, dimensao_embedding)   # tabela: 4 x 256 (1 linha/posição)
    return camada_embedding_token, camada_embedding_posicao


def combinar_embeddings(entradas, camada_embedding_token, camada_embedding_posicao):
    """Converte um batch de IDs em embeddings de entrada somando embeddings de token e de posição."""
    comprimento_sequencia = entradas.shape[1]

    embeddings_token   = camada_embedding_token(entradas)                                           # (8, 4, 256): cada ID -> sua linha
    posicoes           = torch.arange(comprimento_sequencia, device=entradas.device)                # [0, 1, 2, 3]
    embeddings_posicao = camada_embedding_posicao(posicoes)                                         # (4, 256): linhas 0, 1, 2, 3
    # NOTA: (8, 4, 256) + (4, 256) funciona graças ao broadcasting do PyTorch:
    # a grade (4, 256) é somada a cada uma das 8 sequências (mesmas posições -> mesmos vetores).
    embeddings_entrada = embeddings_token + embeddings_posicao                                      # (8, 4, 256)

    return embeddings_token, embeddings_posicao, embeddings_entrada


def executar():
    """Monta as duas tabelas de embeddings, processa um batch de Alice e exibe os formatos."""
    alice = carregar_alice()
    camada_embedding_token, camada_embedding_posicao = criar_camadas_embedding()

    loader = criar_dataloader(
        alice,
        batch_size=TAMANHO_BATCH,
        max_length=COMPRIMENTO_MAXIMO,
        stride=PASSO_JANELA,
        shuffle=False,
    )
    entradas, _alvos = next(iter(loader))  # entradas: (8, 4) IDs de tokens

    embeddings_token, embeddings_posicao, embeddings_entrada = combinar_embeddings(
        entradas,
        camada_embedding_token,
        camada_embedding_posicao,
    )

    print("IDs dos tokens     ", tuple(entradas.shape),           f"  {TAMANHO_BATCH} sequências x {COMPRIMENTO_MAXIMO} tokens")
    print("Embeddings de token", tuple(embeddings_token.shape),   f"  ...cada token -> {DIMENSAO_EMBEDDING} números")
    print("Embeddings posição ", tuple(embeddings_posicao.shape), f"  ...um por posição, compartilhado pelas {TAMANHO_BATCH}")
    print("Embeddings entrada ", tuple(embeddings_entrada.shape), "  <- é isto que entra no modelo")

    return entradas, embeddings_token, embeddings_posicao, embeddings_entrada


if __name__ == "__main__":
    executar()
