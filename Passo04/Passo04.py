# ── Passo 04: Download e limpeza dos textos de treino ───────────────────────
# 1. Baixa os livros do Projeto Gutenberg (uma única vez; ficam em cache no disco).
# 2. Remove avisos legais, cabeçalhos, rodapés e sumário, mantendo só a história.
# 3. Prepara `alice` como uma única string longa de texto pronta para os próximos passos.

import os              # manipulação de arquivos e caminhos no sistema
import re              # expressões regulares: busca e substituição de padrões em texto
import ssl             # contexto TLS/SSL para conexões HTTPS seguras
import urllib.request  # download de arquivos a partir de uma URL

DIRETORIO_BASE = os.path.dirname(os.path.abspath(__file__))

LIVROS = {
    "alice":    ("https://www.gutenberg.org/files/11/11-0.txt",     "alice.txt"),
    "sherlock": ("https://www.gutenberg.org/files/1661/1661-0.txt", "sherlock.txt"),
}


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


def carregar_textos(diretorio=DIRETORIO_BASE):
    """Baixa (se necessário), limpa e retorna o dicionário com os textos dos livros."""
    textos = {}
    for nome, (url, arquivo) in LIVROS.items():
        caminho = os.path.join(diretorio, arquivo)
        baixar_livro(url, caminho)
        with open(caminho, "r", encoding="utf-8-sig") as f:
            textos[nome] = limpar_gutenberg(f.read())
        # {:<9} alinha à esquerda; {:>7,} alinha à direita com separador de milhar
        print(f"{nome:<9} {len(textos[nome]):>7,} caracteres")

    alice = textos["alice"]  # string principal que usaremos na maior parte dos próximos passos
    print("\n--- primeiros 350 caracteres do nosso texto de treino ---\n")
    print(alice[:350])       # [:350] = fatiamento (slicing) dos primeiros 350 caracteres
    return textos


if __name__ == "__main__":
    carregar_textos()
