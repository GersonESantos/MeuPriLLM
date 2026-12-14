# ── Passo 14: Três pontos cegos famosos do tokenizador BPE (GPT-2) ───────────
# 1. Reaproveita o tokenizador BPE real do GPT-2 (tiktoken) e a função exibir_tokens() do Passo 13.
# 2. Testa três pontos cegos clássicos que aparecem em modelos de produção:
#    - contagem de letras dentro de subpalavras ("strawberry");
#    - espaços em branco embutidos dentro dos tokens ("  double  spaces");
#    - fatiamento inconsistente de sequências numéricas ("1234567890").
# 3. Exibe os cortes e IDs no terminal, salva a visualização colorida em HTML e explica
#    por que vários enigmas de "a IA não consegue fazer X" começam no tokenizador.

import html      # escapa caracteres especiais (<, >, &) ao montar HTML com segurança
import os        # manipulação de arquivos e caminhos no sistema
import tiktoken  # tokenizador BPE oficial compatível com o GPT-2 (OpenAI)

DIRETORIO_BASE              = os.path.dirname(os.path.abspath(__file__))
CODIFICACAO_BPE             = "gpt2"
TOKENS_ESPECIAIS_PERMITIDOS = {"<|endoftext|>"}
ARQUIVO_HTML                = "pontos_cegos_bpe.html"

# Paleta de cores inspirada em Alice no País das Maravilhas (avental, cogumelo, chave, copas)
PALETA = ["#D8E1EA", "#D6E4DC", "#F0E2BE", "#EED6D3", "#E6DDCB", "#E3D9EC"]

# Três pontos cegos famosos de tokenizadores BPE em modelos reais de produção:
PONTOS_CEGOS = [
    ("strawberry",       "3 tokens, e nenhum deles é uma letra isolada"),
    ("  double  spaces", "espaços em branco fazem parte do próprio token"),
    ("1234567890",       "números são fatiados em pontos estranhos e inconsistentes"),
]


def carregar_tokenizador(codificacao=CODIFICACAO_BPE):
    """Carrega o tokenizador BPE do GPT-2 (50.257 tokens) usando a biblioteca tiktoken."""
    return tiktoken.get_encoding(codificacao)


def tokenizar_bpe(texto, tokenizador, tokens_especiais=TOKENS_ESPECIAIS_PERMITIDOS):
    """Codifica o texto em IDs inteiros e decodifica cada ID isoladamente para mostrar os cortes."""
    # allowed_special libera tokens especiais como "<|endoftext|>" quando presentes no texto
    ids = tokenizador.encode(texto, allowed_special=tokens_especiais)
    # Decodificar um ID por vez revela exatamente onde o BPE cortou cada subpalavra ou espaço
    pecas = [tokenizador.decode([i]) for i in ids]
    return ids, pecas


def gerar_html_tokens(ids, pecas, paleta=PALETA, comentario=None):
    """Monta um bloco HTML com uma caixa colorida por token, a linha de IDs e uma nota opcional."""
    caixas = "".join(
        f'<span style="background:{paleta[i % len(paleta)]};padding:3px 5px;margin:1px;'
        f'border-radius:4px;font-family:monospace;white-space:pre">{html.escape(peca)}</span>'
        for i, peca in enumerate(pecas)
    )
    ids_html = " ".join(
        f'<span style="color:#888;font-family:monospace;font-size:0.85em">{idx}</span>'
        for idx in ids
    )
    nota_html = (
        f'<div style="color:#555;font-size:0.9em;margin-bottom:4px">{html.escape(comentario)}</div>'
        if comentario
        else ""
    )
    return (
        f'<div style="margin:14px 0">'
        f'{nota_html}'
        f'<div>{caixas}</div>'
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


def exibir_tokens(texto, tokenizador=None, paleta=PALETA, comentario=None):
    """Exibe onde o BPE corta o texto (no terminal e, se disponível, como HTML no notebook)."""
    if tokenizador is None:
        tokenizador = carregar_tokenizador()

    ids, pecas = tokenizar_bpe(texto, tokenizador)
    bloco_html = gerar_html_tokens(ids, pecas, paleta=paleta, comentario=comentario)
    exibir_html_notebook(bloco_html)

    # No terminal, cada token aparece entre colchetes para deixar espaços múltiplos visíveis
    caixas_texto = "".join(f"[{peca}]" for peca in pecas)
    ids_texto = " ".join(str(i) for i in ids)

    if comentario:
        print(f"# {comentario}")
    print(f"texto  : {texto!r}")
    print(f"tokens : {caixas_texto}")
    print(f"ids    : {ids_texto}  -> {len(ids)} tokens\n")
    return ids, pecas, bloco_html


def salvar_visualizacao_html(blocos_html, caminho):
    """Salva todos os casos de pontos cegos em uma página HTML standalone para abrir no navegador."""
    documento = (
        "<!DOCTYPE html>\n"
        '<html lang="pt-BR">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        "  <title>Passo 14 — Pontos Cegos do Tokenizador BPE (GPT-2)</title>\n"
        "  <style>\n"
        "    body { font-family: system-ui, sans-serif; max-width: 820px; margin: 32px auto; padding: 0 16px; color: #222; }\n"
        "    h1 { font-size: 1.35rem; margin-bottom: 18px; }\n"
        "    .nota { margin-top: 22px; padding: 12px 14px; background: #F7F4EA; border-left: 4px solid #A5303C; border-radius: 4px; }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        "  <h1>Passo 14 — Três Pontos Cegos do Tokenizador BPE do GPT-2 (<code>tiktoken</code>)</h1>\n"
        + "\n".join(f"  {bloco}" for bloco in blocos_html)
        + '\n  <div class="nota">'
        "💡 Um modelo que enxerga <code>st | raw | berry</code> precisa se esforçar surpreendentemente "
        "para contar a letra <code>r</code>. Muitos enigmas do tipo &ldquo;a IA não consegue fazer X&rdquo; "
        "são, na verdade, enigmas do tokenizador."
        "</div>\n"
        "</body>\n"
        "</html>\n"
    )
    with open(caminho, "w", encoding="utf-8") as arquivo:
        arquivo.write(documento)
    return caminho


def executar():
    """Demonstra os três pontos cegos famosos do BPE do GPT-2 e salva a visualização em HTML."""
    bpe = carregar_tokenizador()

    resultados = []
    blocos_html = []
    for texto, comentario in PONTOS_CEGOS:
        ids, pecas, bloco_html = exibir_tokens(texto, bpe, comentario=comentario)
        resultados.append((texto, ids, pecas))
        blocos_html.append(bloco_html)

    print("💡 Um modelo que enxerga 'st | raw | berry' precisa se esforçar surpreendentemente")
    print("   para contar a letra r. Muitos enigmas de 'a IA não consegue fazer X' são enigmas do tokenizador.")

    caminho_html = os.path.join(DIRETORIO_BASE, ARQUIVO_HTML)
    salvar_visualizacao_html(blocos_html, caminho_html)
    print(f"\n🎨 Visualização colorida salva em: {caminho_html}")
    return bpe, resultados, caminho_html


if __name__ == "__main__":
    executar()