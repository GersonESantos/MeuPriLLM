# ── Passo 24: Mapa de calor (heatmap) da matriz de atenção ──────────────────
# 1. Reaproveita os seis embeddings manuais (6 x 3) da frase "the mad hatter poured more tea"
#    (Passo 19) e o cálculo matricial completo dos pesos de atenção (Passo 23).
# 2. Define a função reutilizável plotar_atencao(), que desenha o mapa de calor (heatmap) de
#    uma matriz de atenção com matplotlib (linhas = token que observa, colunas = token observado)
#    e anota o peso numérico dentro de cada célula positiva.
# 3. Gera o primeiro mapa de calor ("Atenção, sem pesos aprendidos"), salva a imagem em PNG
#    na pasta do passo e exibe o gráfico na tela quando há suporte gráfico interativo.

import os  # manipulação de arquivos e caminhos para salvar o gráfico gerado

import matplotlib                # consulta do backend ativo (interativo vs. não interativo)
import matplotlib.pyplot as plt  # criação de figuras, mapas de calor (imshow) e exibição
import torch                     # PyTorch: tensores, multiplicação de matrizes (@) e softmax

DIRETORIO_BASE = os.path.dirname(os.path.abspath(__file__))

PALAVRAS = ["the", "mad", "hatter", "poured", "more", "tea"]  # os 6 tokens da frase de exemplo

# Cada linha é um token (x^1 a x^6); cada coluna é uma das 3 dimensões do embedding
VALORES_EMBEDDINGS = [
    [0.43, 0.15, 0.89],  # the    (x^1)
    [0.55, 0.87, 0.66],  # mad    (x^2)
    [0.57, 0.85, 0.64],  # hatter (x^3)
    [0.22, 0.58, 0.33],  # poured (x^4)
    [0.77, 0.25, 0.10],  # more   (x^5)
    [0.05, 0.80, 0.55],  # tea    (x^6)
]

TITULO_MAPA     = "Atenção, sem pesos aprendidos"  # título exibido no topo do heatmap
MAPA_CORES      = "YlOrBr"                         # escala quente: amarelo -> laranja -> marrom
TAMANHO_FIGURA  = (4.6, 4.0)                       # largura e altura da figura em polegadas
ARQUIVO_GRAFICO = "mapa_calor_atencao.png"         # nome do PNG salvo na pasta do passo
DPI_GRAFICO     = 150                              # resolução da imagem salva em disco


def criar_embeddings_exemplo(valores=VALORES_EMBEDDINGS):
    """Cria o tensor (num_tokens, dimensao) com os embeddings manuais de demonstração."""
    return torch.tensor(valores, dtype=torch.float32)  # formato (6, 3): 6 tokens, 3 números cada


def calcular_pontuacoes_atencao(entradas):
    """Compara todos os tokens entre si via produto matricial: (6, 3) @ (3, 6) -> (6, 6)."""
    return entradas @ entradas.T  # entrada [i, j] = produto escalar entre token i e token j


def calcular_pesos_atencao(pontuacoes, dim=-1):
    """Normaliza cada linha da matriz de pontuações via softmax para que todas somem 1."""
    # dim=-1: normaliza ao longo do último eixo (ao longo de cada linha da matriz)
    return torch.softmax(pontuacoes, dim=dim)


def plotar_atencao(pesos, palavras, titulo, ax=None, mapa_cores=MAPA_CORES):
    """Mapa de calor de uma matriz de atenção: linhas = token que observa, colunas = token observado."""
    if ax is None:
        _, ax = plt.subplots(figsize=TAMANHO_FIGURA)

    # detach = descarta rastreamento de gradiente; cpu = sai da GPU; numpy = array comum
    w = pesos.detach().cpu().numpy()
    ax.imshow(w, cmap=mapa_cores, vmin=0, vmax=w.max())

    ax.set_xticks(range(len(palavras)), palavras, rotation=45, ha="right")
    ax.set_yticks(range(len(palavras)), palavras)
    ax.set_xlabel("prestando atenção EM")
    ax.set_ylabel("token")
    ax.set_title(titulo, fontsize=10)

    # Escreve o número dentro de cada célula com peso positivo (células zeradas ficam limpas)
    for i in range(len(palavras)):
        for j in range(len(palavras)):
            if w[i, j] > 0:
                cor_texto = "white" if w[i, j] > w.max() * 0.6 else "black"
                ax.text(
                    j,
                    i,
                    f"{w[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=cor_texto,
                )

    return ax


def salvar_mapa_atencao(figura, caminho, dpi=DPI_GRAFICO):
    """Ajusta o layout e salva o mapa de calor em PNG no caminho informado."""
    figura.tight_layout()
    figura.savefig(caminho, dpi=dpi, bbox_inches="tight")
    return caminho


def backend_interativo():
    """Indica se o backend atual do matplotlib suporta abrir uma janela interativa."""
    backend = matplotlib.get_backend().lower()
    backends_nao_interativos = {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}
    return backend not in backends_nao_interativos


def exibir_resumo_mapa(pesos, palavras=PALAVRAS):
    """Imprime um resumo textual da faixa de pesos e do foco principal de cada token."""
    print(f"Matriz de atenção plotada: formato {tuple(pesos.shape)}")
    print(
        f"Faixa de pesos: mínimo = {pesos.min().item():.4f} | "
        f"máximo = {pesos.max().item():.4f}\n"
    )
    print("Maior foco de atenção por token:")
    for palavra, linha in zip(palavras, pesos):
        indice_max = int(torch.argmax(linha).item())
        print(f"  {palavra:<7} -> {palavras[indice_max]:<7} ({linha[indice_max].item():.2f})")


def executar(exibir=True, salvar=True):
    """Calcula a matriz de atenção, desenha o mapa de calor, salva em PNG e exibe o gráfico."""
    entradas = criar_embeddings_exemplo()
    pontuacoes = calcular_pontuacoes_atencao(entradas)
    pesos = calcular_pesos_atencao(pontuacoes, dim=-1)

    ax = plotar_atencao(pesos, PALAVRAS, TITULO_MAPA)
    figura = ax.figure
    figura.tight_layout()

    exibir_resumo_mapa(pesos, palavras=PALAVRAS)

    caminho_grafico = None
    if salvar:
        caminho_grafico = os.path.join(DIRETORIO_BASE, ARQUIVO_GRAFICO)
        salvar_mapa_atencao(figura, caminho_grafico)
        print(f"\nMapa de calor salvo em: {caminho_grafico}")

    if exibir and backend_interativo():
        plt.show()
    else:
        plt.close(figura)

    return entradas, pontuacoes, pesos, ax, caminho_grafico


if __name__ == "__main__":
    executar()
