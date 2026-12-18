# ── Passo 13: Tokenizador BPE real do GPT-2 (tiktoken) e visualização de tokens ─
# 1. Carrega o tokenizador BPE real do GPT-2 via tiktoken (50.257 tokens no vocabulário).
# 2. Define exibir_tokens() (alias show_tokens) para fatiar uma frase em subpalavras,
#    mostrar os cortes e IDs no terminal e montar caixas coloridas em HTML.
# 3. Testa o tokenizador em entradas difíceis: palavra inédita ("pizza"), palavras inventadas
#    ("Jabberwocky", "galumphed"), palavra muito longa e mistura de emoji com números.

import html        # escapa caracteres especiais (<, >, &) ao montar HTML com segurança
import os          # manipulação de arquivos e caminhos no sistema
import sys         # leitura de argumentos simples de linha de comando (ex.: --abrir)
import webbrowser  # abre a visualização HTML no navegador padrão quando solicitado
import tiktoken    # tokenizador BPE oficial compatível com o GPT-2 (OpenAI)

DIRETORIO_BASE              = os.path.dirname(os.path.abspath(__file__))
CODIFICACAO_BPE             = "gpt2"
TOKENS_ESPECIAIS_PERMITIDOS = {"<|endoftext|>"}
ARQUIVO_HTML                = "tokens_bpe.html"

# Paleta de cores inspirada em Alice no País das Maravilhas (avental, cogumelo, chave, copas)
PALETA = ["#D8E1EA", "#D6E4DC", "#F0E2BE", "#EED6D3", "#E6DDCB", "#E3D9EC"]

FRASES_EXEMPLO = [
    "Alice ordered a pizza.",
    "The Jabberwocky galumphed back, chortling.",
    "antidisestablishmentarianism",
    "Wonderland 🐇 is 100% mad",
]


def carregar_tokenizador(codificacao=CODIFICACAO_BPE):
    """Carrega o tokenizador BPE do GPT-2 (50.257 tokens) usando a biblioteca tiktoken."""
    return tiktoken.get_encoding(codificacao)


def tokenizar_bpe(texto, tokenizador, tokens_especiais=TOKENS_ESPECIAIS_PERMITIDOS):
    """Codifica o texto em IDs inteiros e decodifica cada ID isoladamente para mostrar os cortes."""
    # allowed_special libera tokens especiais como "<|endoftext|>" quando presentes no texto
    ids = tokenizador.encode(texto, allowed_special=tokens_especiais)
    # Decodificar um ID por vez revela exatamente onde o BPE cortou cada subpalavra ou byte
    pecas = [tokenizador.decode([i]) for i in ids]
    return ids, pecas


def gerar_html_tokens(ids, pecas, paleta=PALETA):
    """Monta um bloco HTML com uma caixa colorida por token e a linha de IDs logo abaixo."""
    caixas = "".join(
        f'<span style="background:{paleta[i % len(paleta)]};padding:3px 5px;margin:1px;'
        f'border-radius:4px;font-family:monospace;white-space:pre">{html.escape(peca)}</span>'
        for i, peca in enumerate(pecas)
    )
    ids_html = " ".join(
        f'<span style="color:#888;font-family:monospace;font-size:0.85em">{idx}</span>'
        for idx in ids
    )
    return (
        f'<div style="margin:12px 0">'
        f'<div style="line-height:1.9">{caixas}</div>'
        f'<div style="margin-top:4px">{ids_html}'
        f' &nbsp;<b style="color:#A5303C">&rarr; {len(ids)} tokens</b></div>'
        f'</div>'
    )


def exibir_html_notebook(bloco_html):
    """Renderiza o bloco HTML inline quando executado em Jupyter/Colab; ignora no terminal."""
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display

        shell = get_ipython()
        if shell is not None and shell.__class__.__name__ != "TerminalInteractiveShell":
            display(HTML(bloco_html))
            return True
    except ImportError:
        pass
    return False


def exibir_tokens(texto, tokenizador=None, paleta=PALETA):
    """Exibe onde o BPE corta a frase (no terminal e, se disponível, como HTML no notebook)."""
    if tokenizador is None:
        tokenizador = carregar_tokenizador()

    ids, pecas = tokenizar_bpe(texto, tokenizador)
    bloco_html = gerar_html_tokens(ids, pecas, paleta=paleta)
    exibir_html_notebook(bloco_html)

    # No terminal, cada token aparece entre colchetes para deixar espaços iniciais visíveis
    caixas_texto = "".join(f"[{peca}]" for peca in pecas)
    ids_texto = " ".join(str(i) for i in ids)

    print(f"texto  : {texto}")
    print(f"tokens : {caixas_texto}")
    print(f"ids    : {ids_texto}  -> {len(ids)} tokens\n")
    return ids, pecas, bloco_html


def salvar_visualizacao_html(blocos_html, caminho):
    """Salva todas as frases coloridas em uma página HTML standalone para abrir no navegador."""
    documento = (
        "<!DOCTYPE html>\n"
        '<html lang="pt-BR">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        "  <title>Passo 13 — Visualização de Tokens BPE (GPT-2)</title>\n"
        "  <style>\n"
        "    body { font-family: system-ui, sans-serif; max-width: 820px; margin: 32px auto; padding: 0 16px; color: #222; }\n"
        "    h1 { font-size: 1.35rem; margin-bottom: 18px; }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        "  <h1>Passo 13 — Cortes do Tokenizador BPE do GPT-2 (<code>tiktoken</code>)</h1>\n"
        + "\n".join(f"  {bloco}" for bloco in blocos_html)
        + "\n</body>\n"
        "</html>\n"
    )
    with open(caminho, "w", encoding="utf-8") as arquivo:
        arquivo.write(documento)
    return caminho


def executar(abrir_navegador=False):
    """Carrega o BPE do GPT-2, testa as frases de exemplo e gera a visualização em HTML."""
    bpe = carregar_tokenizador()
    print(f"tamanho do vocabulário: {bpe.n_vocab:,}\n")

    resultados = []
    blocos_html = []
    for frase in FRASES_EXEMPLO:
        ids, pecas, bloco_html = exibir_tokens(frase, bpe)
        resultados.append((frase, ids, pecas))
        blocos_html.append(bloco_html)

    caminho_html = os.path.join(DIRETORIO_BASE, ARQUIVO_HTML)
    salvar_visualizacao_html(blocos_html, caminho_html)
    print(f"🎨 Visualização colorida salva em: {caminho_html}")

    if abrir_navegador:
        webbrowser.open(f"file:///{caminho_html.replace(os.sep, '/')}")

    return bpe, resultados, caminho_html


# Alias compatível com o nome da função no notebook original (cell-012)
show_tokens = exibir_tokens


if __name__ == "__main__":
    executar(abrir_navegador="--abrir" in sys.argv[1:])
