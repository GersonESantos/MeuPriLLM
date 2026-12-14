# ── Passo 16: Dataset e DataLoader do PyTorch com janela deslizante ──────────
# 1. Carrega e limpa o texto completo de Alice (reaproveitando o cache dos passos anteriores).
# 2. Implementa GPTDataset (subclasse de torch.utils.data.Dataset) para fatiar o livro em
#    janelas deslizantes de pares (entrada, alvo), onde o alvo é a entrada deslocada em 1 token.
# 3. Envolve o dataset em um DataLoader do PyTorch (criar_dataloader) que entrega batches
#    prontos para o loop de treinamento de um LLM.
# 4. Inspeciona o primeiro batch (4 sequências de 8 tokens, sem sobreposição) em IDs e em texto.

import os                              # manipulação de arquivos e caminhos no sistema
import re                              # expressões regulares para limpeza do texto do Projeto Gutenberg
import ssl                             # contexto TLS/SSL para conexões HTTPS seguras
import urllib.request                  # download de arquivos a partir de uma URL
import tiktoken                        # tokenizador BPE oficial compatível com o GPT-2 (OpenAI)
import torch                           # PyTorch: tensores e infraestrutura de treinamento
from torch.utils.data import DataLoader, Dataset  # abstrações padrão do PyTorch para dados e batches

DIRETORIO_BASE              = os.path.dirname(os.path.abspath(__file__))
URL_ALICE                   = "https://www.gutenberg.org/files/11/11-0.txt"
ARQUIVO_ALICE               = "alice.txt"
CODIFICACAO_BPE             = "gpt2"
TOKENS_ESPECIAIS_PERMITIDOS = {"<|endoftext|>"}

TAMANHO_BATCH      = 4  # quantas sequências (janelas) vão juntas em cada batch
COMPRIMENTO_MAXIMO = 8  # quantos tokens cada sequência contém (janela de contexto)
PASSO_JANELA       = 8  # stride == max_length: janelas lado a lado, sem sobreposição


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
        for n in range(15, 3, -1)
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


def executar():
    """Cria o DataLoader sobre Alice e inspeciona o primeiro batch em tensores e texto."""
    alice = carregar_alice()
    bpe = carregar_tokenizador()

    # stride == max_length significa que as janelas cobrem o texto lado a lado, sem sobreposição
    loader = criar_dataloader(
        alice,
        batch_size=TAMANHO_BATCH,
        max_length=COMPRIMENTO_MAXIMO,
        stride=PASSO_JANELA,
        shuffle=False,
        tokenizador=bpe,
    )
    entradas, alvos = next(iter(loader))  # iter() inicia o percurso; next() pega o primeiro batch

    print("Formato das entradas:", tuple(entradas.shape), " = (batch_size, max_length)")
    print(f"Entradas ({TAMANHO_BATCH} sequências de {COMPRIMENTO_MAXIMO} tokens):\n", entradas, "\n")
    print("Alvos (os mesmos tokens, deslocados uma posição para a esquerda):\n", alvos, "\n")
    print("Linha 0 como texto:")
    print("  entrada:", repr(bpe.decode(entradas[0].tolist())))  # .tolist() transforma tensor em lista Python
    print("  alvo   :", repr(bpe.decode(alvos[0].tolist())))

    return bpe, loader, entradas, alvos


if __name__ == "__main__":
    executar()
