# ── Passo 15: Tokenizando o livro inteiro com BPE e o jogo do próximo token ──
# 1. Carrega e limpa o texto completo de Alice (reaproveitando o cache dos passos anteriores).
# 2. Carrega o tokenizador BPE real do GPT-2 (tiktoken) e codifica todo o romance em IDs inteiros.
# 3. Pula os 50 primeiros tokens (página de título) e demonstra, passo a passo, o jogo de
#    "prever o próximo token" (pares contexto -> alvo) com uma janela de contexto de tamanho 4.

import os              # manipulação de arquivos e caminhos no sistema
import re              # expressões regulares para limpeza do texto do Projeto Gutenberg
import ssl             # contexto TLS/SSL para conexões HTTPS seguras
import urllib.request  # download de arquivos a partir de uma URL
import tiktoken        # tokenizador BPE oficial compatível com o GPT-2 (OpenAI)

DIRETORIO_BASE   = os.path.dirname(os.path.abspath(__file__))
URL_ALICE        = "https://www.gutenberg.org/files/11/11-0.txt"
ARQUIVO_ALICE    = "alice.txt"
CODIFICACAO_BPE  = "gpt2"

INICIO_AMOSTRA   = 50  # pula a página de título; começa 50 tokens adiante no livro
TAMANHO_CONTEXTO = 4   # quantos tokens o modelo pode enxergar na janela de contexto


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
        for n in range(14, 3, -1)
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


def gerar_pares_proximo_token(ids_amostra, tamanho_contexto=TAMANHO_CONTEXTO):
    """Monta os pares (contexto, alvo) para cada passo do jogo de prever o próximo token."""
    pares = []
    for i in range(1, tamanho_contexto + 1):
        contexto = ids_amostra[:i]  # os primeiros i tokens...
        alvo     = ids_amostra[i]   # ...e o token que vem imediatamente depois
        pares.append((contexto, alvo))
    return pares


def exibir_jogo_proximo_token(pares, tokenizador):
    """Exibe cada par (contexto -> próximo token) decodificado em texto legível."""
    for contexto, alvo in pares:
        print(f"{tokenizador.decode(contexto)!r:<45} ---> {tokenizador.decode([alvo])!r}")


def executar():
    """Codifica Alice com o BPE do GPT-2 e demonstra o jogo de prever o próximo token."""
    alice = carregar_alice()
    bpe = carregar_tokenizador()

    tokens_livro = bpe.encode(alice)  # o romance inteiro como uma lista de inteiros
    print(f"Alice no País das Maravilhas = {len(tokens_livro):,} tokens GPT-2\n")

    amostra_ids = tokens_livro[INICIO_AMOSTRA:]  # pula a página de título; começa 50 tokens adiante
    pares = gerar_pares_proximo_token(amostra_ids, tamanho_contexto=TAMANHO_CONTEXTO)
    exibir_jogo_proximo_token(pares, bpe)

    return bpe, tokens_livro, amostra_ids, pares


if __name__ == "__main__":
    executar()
