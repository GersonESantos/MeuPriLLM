# ── Passo 07: A limitação de contexto do modelo de bigrama ────────────────────
# 1. Carrega o texto limpo de Alice (reaproveitando o cache dos passos anteriores ou baixando).
# 2. Divide o livro em palavras e treina o modelo de bigrama (dicionário de contadores).
# 3. Mostra a falha do modelo em câmera lenta: dois contextos completamente diferentes
#    que terminam na mesma palavra recebem a MESMA continuação, porque o bigrama só
#    enxerga a última palavra e descarta todo o resto.

import os                                     # manipulação de arquivos e caminhos no sistema
import random                                 # sorteios pseudoaleatórios com semente reproduzível
import re                                     # expressões regulares: busca e substituição de padrões em texto
import ssl                                    # contexto TLS/SSL para conexões HTTPS seguras
import urllib.request                         # download de arquivos a partir de uma URL
from collections import Counter, defaultdict  # estruturas de contagem e dicionário com valor padrão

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
    """Carrega e limpa o texto de Alice, reaproveitando o arquivo local ou dos passos anteriores."""
    candidatos = [
        os.path.join(diretorio, ARQUIVO_ALICE),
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


def gerar_texto(palavra_inicial, seguintes, palavras, n_palavras=40, semente=7):
    """Joga um dado viciado sobre 'o que veio depois no livro', uma palavra por vez."""
    rng = random.Random(semente)           # gerador aleatório com semente fixa para resultados reproduzíveis
    saida = [palavra_inicial.lower()]
    for _ in range(n_palavras):
        opcoes = seguintes.get(saida[-1])  # saida[-1] = ÚLTIMA palavra gerada até agora (é só o que o modelo enxerga!)
        if not opcoes:                     # beco sem saída (palavra só no final do livro ou desconhecida) -> reinicia
            saida.append(rng.choice(palavras))
            continue
        candidatas  = list(opcoes.keys())    # possíveis próximas palavras
        frequencias = list(opcoes.values())  # quantas vezes cada uma apareceu logo depois
        saida.append(rng.choices(candidatas, weights=frequencias)[0])  # sorteio ponderado pela frequência
    return " ".join(saida)


def continuar_contexto(contexto, seguintes, palavras, n_palavras=8, semente=3):
    """Gera uma continuação olhando apenas para a última palavra do contexto (descartando o resto)."""
    ultima_palavra = contexto.split()[-1]
    gerado = gerar_texto(ultima_palavra, seguintes, palavras, n_palavras=n_palavras, semente=semente)
    # .split(" ", 1)[1] remove a palavra semente ("and") do início do texto gerado
    return gerado.split(" ", 1)[1]


def executar():
    """Demonstra em câmera lenta a falha do bigrama ao ignorar o contexto anterior."""
    alice = carregar_alice()
    palavras = tokenizar_palavras(alice)
    seguintes = treinar_bigrama(palavras)

    contexto_a = "the white rabbit checked his pocket watch and"
    contexto_b = "the duchess threw the baby at alice and"

    print("Contexto A:", contexto_a)
    print("Contexto B:", contexto_b)
    print("\nAmbos terminam na palavra 'and'. Portanto, a previsão do modelo burro é a mesma:\n")

    continuacao_a = continuar_contexto(contexto_a, seguintes, palavras, n_palavras=8, semente=3)
    continuacao_b = continuar_contexto(contexto_b, seguintes, palavras, n_palavras=8, semente=3)

    print("A ->", contexto_a, "|", continuacao_a)
    print("B ->", contexto_b, "|", continuacao_b)

    print("\n💡 Continuações idênticas. O modelo jogou fora tudo o que importava.")
    return continuacao_a, continuacao_b


if __name__ == "__main__":
    executar()
