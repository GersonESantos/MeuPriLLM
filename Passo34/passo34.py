# ── Passo 34: Função de ativação GELU (e comparação com ReLU) ─────────────────
# 1. Define a classe reutilizável GELU(nn.Module) utilizando a aproximação via tanh
#    adotada no GPT-2: 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3))).
# 2. Gera 200 valores igualmente espaçados entre -3 e 3 e avalia lado a lado a
#    curva da GELU e da ReLU (nn.ReLU), destacando a diferença logo à esquerda de zero:
#    a ReLU tem um canto rígido em 0, enquanto a GELU forma uma suave depressão.
# 3. Plota os dois gráficos lado a lado (1 x 2), salva o comparativo em PNG, exibe
#    a janela gráfica quando há suporte interativo e imprime a observação sobre o
#    gradiente vivo da GELU.

import os  # manipulação de arquivos e caminhos para salvar o gráfico comparativo

import matplotlib                # consulta do backend ativo (interativo vs. não interativo)
import matplotlib.pyplot as plt  # criação de subplots lado a lado, curvas e exibição
import torch                     # PyTorch: linspace, tanh, sqrt, pow e constante pi
import torch.nn as nn            # módulos de redes neurais: nn.Module e nn.ReLU

DIRETORIO_BASE = os.path.dirname(os.path.abspath(__file__))

LIMITE_INFERIOR = -3.0  # início do intervalo de avaliação das funções de ativação
LIMITE_SUPERIOR = 3.0   # fim do intervalo de avaliação das funções de ativação
NUM_PONTOS      = 200   # 200 números igualmente espaçados de -3 a 3

TAMANHO_FIGURA  = (7.0, 3.0)          # largura e altura (em polegadas) para 2 painéis
LARGURA_LINHA   = 2                   # espessura da curva no gráfico
ALPHA_GRADE     = 0.3                 # transparência da grade de fundo
ARQUIVO_GRAFICO = "gelu_vs_relu.png"  # PNG salvo na pasta do passo
DPI_GRAFICO     = 150                 # resolução da imagem salva em disco


class GELU(nn.Module):
    """Função de ativação GELU (aproximação via tanh utilizada no GPT-2)."""

    def forward(self, x):
        """Aplica a aproximação tanh da GELU elemento a elemento, preservando o formato de x."""
        # Esta é a "aproximação via tanh" da GELU — a versão exata usa a CDF Gaussiana
        return 0.5 * x * (
            1
            + torch.tanh(
                torch.sqrt(torch.tensor(2.0 / torch.pi))
                * (x + 0.044715 * torch.pow(x, 3))
            )
        )


def criar_entradas(
    limite_inferior=LIMITE_INFERIOR,
    limite_superior=LIMITE_SUPERIOR,
    num_pontos=NUM_PONTOS,
):
    """Gera `num_pontos` valores igualmente espaçados entre `limite_inferior` e `limite_superior`."""
    return torch.linspace(limite_inferior, limite_superior, num_pontos)


def criar_ativacoes():
    """Instancia as duas funções de ativação comparadas neste passo: GELU e ReLU."""
    return [(GELU(), "GELU"), (nn.ReLU(), "ReLU")]


def avaliar_ativacoes(entradas, ativacoes):
    """Avalia cada função de ativação sobre `entradas`, retornando pares (rotulo, saida)."""
    return [(rotulo, funcao(entradas)) for funcao, rotulo in ativacoes]


def exibir_resultados():
    """Imprime a comparação qualitativa entre o comportamento de ReLU e GELU perto de zero."""
    print(
        "Observe a região logo à esquerda de zero. "
        "ReLU: linha reta morta. GELU: uma suave depressão."
    )
    print("Essa depressão é um gradiente vivo.")


def plotar_comparacao_ativacoes(
    entradas,
    resultados,
    tamanho_figura=TAMANHO_FIGURA,
    largura_linha=LARGURA_LINHA,
    alpha_grade=ALPHA_GRADE,
):
    """Desenha lado a lado (1 x 2) as curvas de ativação da GELU e da ReLU sobre o mesmo domínio."""
    figura, eixos = plt.subplots(1, len(resultados), figsize=tamanho_figura)
    x_np = entradas.detach().cpu().numpy()

    for ax, (rotulo, saida) in zip(eixos, resultados):
        y_np = saida.detach().cpu().numpy()
        ax.plot(x_np, y_np, lw=largura_linha)
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
        ax.set_title(rotulo)
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.grid(alpha=alpha_grade)

    figura.tight_layout()
    return figura, eixos


def salvar_grafico(figura, caminho, dpi=DPI_GRAFICO):
    """Ajusta o layout e salva o gráfico comparativo em PNG no caminho informado."""
    figura.tight_layout()
    figura.savefig(caminho, dpi=dpi, bbox_inches="tight")
    return caminho


def backend_interativo():
    """Indica se o backend atual do matplotlib suporta abrir uma janela interativa."""
    backend = matplotlib.get_backend().lower()
    backends_nao_interativos = {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}
    return backend not in backends_nao_interativos


def executar(exibir=True, salvar=True):
    """Avalia GELU e ReLU de -3 a 3, exibe a conclusão, salva o gráfico em PNG e plota."""
    entradas = criar_entradas(
        limite_inferior=LIMITE_INFERIOR,
        limite_superior=LIMITE_SUPERIOR,
        num_pontos=NUM_PONTOS,
    )
    ativacoes = criar_ativacoes()
    resultados = avaliar_ativacoes(entradas, ativacoes)

    figura, eixos = plotar_comparacao_ativacoes(
        entradas,
        resultados,
        tamanho_figura=TAMANHO_FIGURA,
        largura_linha=LARGURA_LINHA,
        alpha_grade=ALPHA_GRADE,
    )

    exibir_resultados()

    caminho_grafico = None
    if salvar:
        caminho_grafico = os.path.join(DIRETORIO_BASE, ARQUIVO_GRAFICO)
        salvar_grafico(figura, caminho_grafico)
        print(f"\nGráfico comparativo salvo em: {caminho_grafico}")

    if exibir and backend_interativo():
        plt.show()
    else:
        plt.close(figura)

    return entradas, ativacoes, resultados, figura, eixos, caminho_grafico


if __name__ == "__main__":
    executar()
