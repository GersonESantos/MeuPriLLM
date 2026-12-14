# ── Passo 32: Intuição da normalização de camada (LayerNorm manual) ──────────
# 1. Gera um pequeno lote aleatório de formato (2, 5) (2 exemplos, 5 atributos cada)
#    com semente 123 e passa os dados por uma camada sequencial Linear(5, 6) + ReLU,
#    produzindo ativações brutas de formato (2, 6) com médias e variâncias arbitrárias.
# 2. Normaliza cada linha manualmente — subtraindo a média por linha (dim=-1, keepdim=True)
#    e dividindo pela raiz quadrada da variância — demonstrando que a média vai para ~0
#    e a variância vai para ~1 em cada exemplo de forma independente.
# 3. Plota os valores antes e depois da normalização lado a lado (1 x 2), salva o gráfico
#    comparativo em PNG e exibe a janela gráfica quando há suporte interativo.

import os  # manipulação de arquivos e caminhos para salvar o gráfico comparativo

import matplotlib                # consulta do backend ativo (interativo vs. não interativo)
import matplotlib.pyplot as plt  # criação de subplots lado a lado, curvas e exibição
import torch                     # PyTorch: tensores, semente aleatória, média, variância e raiz
import torch.nn as nn            # módulos de redes neurais: nn.Sequential, nn.Linear e nn.ReLU

DIRETORIO_BASE = os.path.dirname(os.path.abspath(__file__))

SEMENTE          = 123  # fixa o gerador aleatório para reproduzir entrada e pesos da camada
NUM_EXEMPLOS     = 2    # quantidade de exemplos (linhas) no lote de demonstração
DIMENSAO_ENTRADA = 5    # número de características (features) de entrada por exemplo
DIMENSAO_SAIDA   = 6    # número de características (features) de saída da camada Linear

TITULO_ANTES    = "Antes da LayerNorm"               # título do painel esquerdo (saída bruta)
TITULO_DEPOIS   = "Depois da LayerNorm"              # título do painel direito (saída normalizada)
TAMANHO_FIGURA  = (8.0, 2.8)                         # largura e altura (em polegadas) para 2 painéis
ARQUIVO_GRAFICO = "layernorm_antes_e_depois.png"     # PNG salvo na pasta do passo
DPI_GRAFICO     = 150                                # resolução da imagem salva em disco


def criar_lote_exemplo(
    num_exemplos=NUM_EXEMPLOS,
    dimensao_entrada=DIMENSAO_ENTRADA,
    semente=None,
):
    """Gera um lote de números aleatórios normais com formato (num_exemplos, dimensao_entrada)."""
    if semente is not None:
        torch.manual_seed(semente)
    return torch.randn(num_exemplos, dimensao_entrada)  # (2, 5): 2 exemplos, 5 features cada


def criar_camada_exemplo(
    dimensao_entrada=DIMENSAO_ENTRADA,
    dimensao_saida=DIMENSAO_SAIDA,
    semente=None,
):
    """Cria a camada sequencial Linear(d_in, d_out) seguida de ativação não linear ReLU."""
    if semente is not None:
        torch.manual_seed(semente)
    # nn.Sequential executa as camadas cadastradas em sequência: primeiro Linear, depois ReLU
    return nn.Sequential(nn.Linear(dimensao_entrada, dimensao_saida), nn.ReLU())


def calcular_estatisticas_por_linha(tensor, dim=-1, manter_dimensao=False):
    """Calcula média e variância ao longo do último eixo (uma estatística por exemplo/linha)."""
    # dim=-1: agrega ao longo das features de cada exemplo; keepdim=True preserva (2, 1) p/ broadcast
    media = tensor.mean(dim=dim, keepdim=manter_dimensao)
    variancia = tensor.var(dim=dim, keepdim=manter_dimensao)
    return media, variancia


def normalizar_manualmente(saida):
    """Centraliza cada linha na média 0 e escala pelo desvio-padrão (variância ~1)."""
    media, variancia = calcular_estatisticas_por_linha(saida, dim=-1, manter_dimensao=True)
    # (2, 6) - (2, 1) -> broadcast por linha; depois divide pela raiz da variância (desvio-padrão)
    normalizada = (saida - media) / torch.sqrt(variancia)
    return normalizada, media, variancia


def exibir_resultados(saida_bruta, saida_normalizada):
    """Imprime os tensores, médias e variâncias por linha antes e depois da normalização."""
    media_antes, var_antes = calcular_estatisticas_por_linha(saida_bruta, dim=-1)
    media_depois, var_depois = calcular_estatisticas_por_linha(saida_normalizada, dim=-1)

    print("saída bruta da camada:\n", saida_bruta)
    print("\nmédia por linha:    ", media_antes.tolist())
    print("variância por linha:", var_antes.tolist())

    # sci_mode=False evita notação científica (imprime 0.0000 em vez de 1e-08 nos tensores)
    torch.set_printoptions(sci_mode=False)
    print("\napós normalizar:\n", saida_normalizada)
    print("\nmédia agora ~0:    ", media_depois.tolist())
    print("variância agora ~1:", var_depois.tolist())


def plotar_antes_e_depois(
    saida_bruta,
    saida_normalizada,
    titulo_antes=TITULO_ANTES,
    titulo_depois=TITULO_DEPOIS,
    tamanho_figura=TAMANHO_FIGURA,
):
    """Desenha lado a lado os valores das features de cada exemplo antes e depois da LayerNorm."""
    figura, eixos = plt.subplots(1, 2, figsize=tamanho_figura)
    paineis = [
        (eixos[0], saida_bruta, titulo_antes),
        (eixos[1], saida_normalizada, titulo_depois),
    ]

    for ax, dados, titulo in paineis:
        for indice_exemplo in range(dados.shape[0]):
            valores = dados[indice_exemplo].detach().cpu().numpy()
            ax.plot(valores, "o-", label=f"exemplo {indice_exemplo}")
        ax.axhline(0, color="gray", lw=0.6)
        ax.set_title(titulo)
        ax.set_xlabel("característica (feature)")
        ax.set_ylabel("valor")
        ax.legend(fontsize=8)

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


def executar(exibir=True, salvar=True, semente=SEMENTE):
    """Passa um lote pela camada Linear+ReLU, normaliza manualmente, exibe métricas e plota."""
    if semente is not None:
        # Fixa a semente uma única vez antes da entrada e da camada para reproduzir o notebook
        torch.manual_seed(semente)

    lote_exemplo = criar_lote_exemplo(
        num_exemplos=NUM_EXEMPLOS,
        dimensao_entrada=DIMENSAO_ENTRADA,
    )
    camada = criar_camada_exemplo(
        dimensao_entrada=DIMENSAO_ENTRADA,
        dimensao_saida=DIMENSAO_SAIDA,
    )
    saida_bruta = camada(lote_exemplo)  # (2, 5) -> (2, 6)
    saida_normalizada, _, _ = normalizar_manualmente(saida_bruta)

    exibir_resultados(saida_bruta, saida_normalizada)

    figura, eixos = plotar_antes_e_depois(
        saida_bruta,
        saida_normalizada,
        titulo_antes=TITULO_ANTES,
        titulo_depois=TITULO_DEPOIS,
        tamanho_figura=TAMANHO_FIGURA,
    )

    caminho_grafico = None
    if salvar:
        caminho_grafico = os.path.join(DIRETORIO_BASE, ARQUIVO_GRAFICO)
        salvar_grafico(figura, caminho_grafico)
        print(f"\nGráfico comparativo salvo em: {caminho_grafico}")

    if exibir and backend_interativo():
        plt.show()
    else:
        plt.close(figura)

    return lote_exemplo, camada, saida_bruta, saida_normalizada, figura, eixos, caminho_grafico


if __name__ == "__main__":
    executar()
