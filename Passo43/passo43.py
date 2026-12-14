# ── Passo 43: Divisão treino/validação (90/10) de Alice ─────────────────────
# 1. Reaproveita o carregamento e a limpeza de Alice (Passo 04 / Passo 15) e o
#    tokenizador BPE oficial do GPT-2 via tiktoken (Passo 13) para manter o
#    script totalmente autocontido.
# 2. Fatia o texto limpo de Alice na proporção 90/10 por caracteres: os
#    primeiros 90% formam o conjunto de treino (train_data) e os últimos 10%
#    ficam retidos como conjunto de validação (val_data).
# 3. Codifica cada fatia com o tokenizador BPE e exibe o total de caracteres e
#    de tokens de treino e de validação, preparando o terreno para os
#    DataLoaders de treinamento.

import os              # manipulação de arquivos e caminhos no sistema
import re              # expressões regulares para limpeza do texto do Projeto Gutenberg
import ssl             # contexto TLS/SSL para conexões HTTPS seguras
import urllib.request  # download de arquivos a partir de uma URL
import tiktoken        # tokenizador BPE oficial compatível com o GPT-2 (50.257 tokens, Passo 13)

DIRETORIO_BASE   = os.path.dirname(os.path.abspath(__file__))
URL_ALICE        = "https://www.gutenberg.org/files/11/11-0.txt"
ARQUIVO_ALICE    = "alice.txt"
CODIFICACAO_BPE  = "gpt2"  # vocabulário BPE oficial do GPT-2 no tiktoken (Passo 13)
PROPORCAO_TREINO = 0.90    # 90% iniciais para treinar; 10% finais retidos para validação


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
        for n in range(42, 3, -1)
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
    """Fatia o texto por caracteres em conjunto de treino (início) e validação (final)."""
    indice_corte = int(proporcao_treino * len(texto))
    dados_treino, dados_validacao = texto[:indice_corte], texto[indice_corte:]
    return dados_treino, dados_validacao, indice_corte


def tokenizar_divisao(dados_treino, dados_validacao, tokenizador):
    """Codifica as fatias de treino e de validação em listas de IDs de tokens BPE."""
    tokens_treino = tokenizador.encode(dados_treino)
    tokens_validacao = tokenizador.encode(dados_validacao)
    return tokens_treino, tokens_validacao


def exibir_resultados(dados_treino, dados_validacao, tokens_treino, tokens_validacao):
    """Exibe o total de caracteres e de tokens BPE em cada fatia da divisão 90/10."""
    print(f"caracteres de treino:    {len(dados_treino):,}")
    print(f"caracteres de validação: {len(dados_validacao):,}")
    print(f"tokens de treino:        {len(tokens_treino):,}")
    print(f"tokens de validação:     {len(tokens_validacao):,}")


def executar(proporcao_treino=PROPORCAO_TREINO, diretorio=DIRETORIO_BASE):
    """Carrega Alice e o BPE do GPT-2, faz a divisão 90/10 por caracteres e exibe as contagens."""
    alice = carregar_alice(diretorio=diretorio)
    bpe = carregar_tokenizador()

    dados_treino, dados_validacao, indice_corte = dividir_treino_validacao(
        alice,
        proporcao_treino=proporcao_treino,
    )
    tokens_treino, tokens_validacao = tokenizar_divisao(dados_treino, dados_validacao, bpe)

    exibir_resultados(
        dados_treino=dados_treino,
        dados_validacao=dados_validacao,
        tokens_treino=tokens_treino,
        tokens_validacao=tokens_validacao,
    )
    return bpe, alice, dados_treino, dados_validacao, indice_corte, tokens_treino, tokens_validacao


if __name__ == "__main__":
    executar()
