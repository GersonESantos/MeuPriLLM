# ── Passo 10: Tokenizador simples com encode e decode (SimpleTokenizerV1) ────
# 1. Carrega o texto limpo de Alice, tokeniza e constrói o vocabulário (Passos 08–09).
# 2. Envolve o vocabulário em uma classe com dois métodos:
#      encode(texto) -> lista de IDs inteiros  (o que o modelo consome)
#      decode(ids)   -> texto                  (o que lemos de volta)
# 3. Uma "class" agrupa dados (as duas tabelas de consulta) com as funções que os usam.

import os              # manipulação de arquivos e caminhos no sistema
import re              # expressões regulares: busca, divisão e substituição por padrões
import ssl             # contexto TLS/SSL para conexões HTTPS seguras
import urllib.request  # download de arquivos a partir de uma URL

DIRETORIO_BASE = os.path.dirname(os.path.abspath(__file__))
URL_ALICE      = "https://www.gutenberg.org/files/11/11-0.txt"
ARQUIVO_ALICE  = "alice.txt"

# Padrão completo de separação definido no Passo 08:
#   [,.:;?_!"()\']  qualquer um destes sinais de pontuação
#   |--             ou um travessão duplo
#   |\s             ou qualquer caractere de espaço em branco
PADRAO_SEPARACAO = r'([,.:;?_!"()\']|--|\s)'

FRASE_EXEMPLO = "Alice was beginning to get very tired of sitting by her sister."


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
    candidatos = [
        os.path.join(diretorio, ARQUIVO_ALICE),
        os.path.normpath(os.path.join(diretorio, "..", "Passo09", ARQUIVO_ALICE)),
        os.path.normpath(os.path.join(diretorio, "..", "Passo08", ARQUIVO_ALICE)),
        os.path.normpath(os.path.join(diretorio, "..", "Passo07", ARQUIVO_ALICE)),
        os.path.normpath(os.path.join(diretorio, "..", "Passo06", ARQUIVO_ALICE)),
        os.path.normpath(os.path.join(diretorio, "..", "Passo05", ARQUIVO_ALICE)),
        os.path.normpath(os.path.join(diretorio, "..", "Passo04", ARQUIVO_ALICE)),
    ]

    caminho = next((c for c in candidatos if os.path.exists(c)), None)
    if caminho is None:
        caminho = candidatos[0]
        baixar_livro(URL_ALICE, caminho)

    with open(caminho, "r", encoding="utf-8-sig") as f:
        return limpar_gutenberg(f.read())


def tokenizar(texto, padrao=PADRAO_SEPARACAO):
    """Aplica o padrão de separação ao texto, preservando pontuação e removendo espaços vazios."""
    # .strip() descarta pedaços vazios ou compostos apenas por espaços em branco
    return [t.strip() for t in re.split(padrao, texto) if t.strip()]


def construir_vocabulario(tokens):
    """Constrói o vocabulário: cada token único (em ordem alfabética) recebe um ID inteiro."""
    # sorted(set(...)) remove duplicatas e ordena os tokens alfabeticamente
    palavras_unicas = sorted(set(tokens))
    return {token: idx for idx, token in enumerate(palavras_unicas)}


class SimpleTokenizerV1:
    """Converte texto <-> IDs de tokens usando um vocabulário fixo no nível de palavras."""

    def __init__(self, vocabulario):                              # __init__ roda uma vez ao criar o objeto
        self.str_to_int = vocabulario                             # "Alice" -> 19
        self.int_to_str = {i: s for s, i in vocabulario.items()}  # 19 -> "Alice" (mapa reverso)

    def encode(self, texto):
        """Converte uma string de texto em uma lista de IDs inteiros."""
        tokens = tokenizar(texto)
        return [self.str_to_int[t] for t in tokens]               # consulta o ID de cada token

    def decode(self, ids):
        """Converte uma lista de IDs inteiros de volta em texto legível."""
        texto = " ".join(self.int_to_str[i] for i in ids)         # IDs -> tokens, unidos por espaços
        return re.sub(r'\s+([,.:;?!"()\'])', r"\1", texto)        # remove o espaço antes da pontuação


def executar():
    """Constrói o vocabulário de Alice, instancia SimpleTokenizerV1 e testa encode/decode."""
    alice = carregar_alice()
    tokens = tokenizar(alice)
    vocabulario = construir_vocabulario(tokens)

    tokenizador = SimpleTokenizerV1(vocabulario)

    ids = tokenizador.encode(FRASE_EXEMPLO)
    decodificado = tokenizador.decode(ids)

    print("codificado:", ids)
    print("decodificado:", decodificado)
    return tokenizador, ids, decodificado


if __name__ == "__main__":
    executar()
