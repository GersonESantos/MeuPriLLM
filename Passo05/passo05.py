# ── Passo 05: Treinamento do modelo de bigrama ──────────────────────────────
# 1. Carrega o texto limpo de Alice (reaproveitando o cache do Passo 04 ou baixando).
# 2. Divide o livro em palavras minúsculas, mantendo apenas letras e apóstrofos.
# 3. "Treina" o modelo de bigrama: para cada palavra, conta quais palavras vêm logo depois.
#    O modelo inteiro é apenas um dicionário de contadores.

import os                                     # manipulação de arquivos e caminhos no sistema
import re                                     # expressões regulares: busca e substituição de padrões em texto
import ssl                                    # contexto TLS/SSL para conexões HTTPS seguras
import urllib.request                         # download de arquivos a partir de uma URL
from collections import Counter, defaultdict  # estruturas de contagem e dicionário com valor padrão
# Counter     = um dicionário que conta ocorrências: Counter("aab") -> {'a': 2, 'b': 1}
# defaultdict = um dicionário que cria automaticamente a chave ausente no primeiro acesso

DIRETORIO_BASE = os.path.dirname(os.path.abspath(__file__))
URL_ALICE      = "https://www.gutenberg.org/files/11/11-0.txt"
ARQUIVO_ALICE  = "alice.txt"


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
    """Carrega e limpa o texto de Alice, reaproveitando o arquivo local ou do Passo 04."""
    caminho_local = os.path.join(diretorio, ARQUIVO_ALICE)
    caminho_passo04 = os.path.normpath(os.path.join(diretorio, "..", "Passo04", ARQUIVO_ALICE))

    if os.path.exists(caminho_local):
        caminho = caminho_local
    elif os.path.exists(caminho_passo04):
        caminho = caminho_passo04
    else:
        caminho = caminho_local
        baixar_livro(URL_ALICE, caminho)

    with open(caminho, "r", encoding="utf-8-sig") as f:
        return limpar_gutenberg(f.read())


def tokenizar_palavras(texto):
    """Quebra o texto em palavras minúsculas (apenas letras e apóstrofos; pontuação é descartada)."""
    return re.findall(r"[a-zA-Z']+", texto.lower())


def treinar_bigrama(palavras):
    """Conta, para cada palavra, todas as palavras que apareceram imediatamente depois dela."""
    # seguintes["alice"] será um Counter com cada palavra que já veio logo após "alice"
    seguintes = defaultdict(Counter)
    for palavra_atual, proxima_palavra in zip(palavras, palavras[1:]):  # zip pareia cada palavra com a seguinte
        seguintes[palavra_atual][proxima_palavra] += 1
    return seguintes


def inspecionar_modelo(seguintes, palavras_exemplo=("alice", "queen", "very", "tea"), top_n=5):
    """Exibe as palavras mais frequentes que seguem cada palavra de exemplo."""
    for palavra in palavras_exemplo:
        top = ", ".join(f"{prox} ({qtd})" for prox, qtd in seguintes[palavra].most_common(top_n))
        print(f"depois de '{palavra}':  {top}")


def executar():
    """Carrega o texto, treina o modelo de bigrama e mostra uma amostra do que ele aprendeu."""
    alice = carregar_alice()
    palavras = tokenizar_palavras(alice)
    print(f"{len(palavras):,} palavras em Alice no País das Maravilhas\n")

    seguintes = treinar_bigrama(palavras)
    inspecionar_modelo(seguintes)
    return seguintes


if __name__ == "__main__":
    executar()
