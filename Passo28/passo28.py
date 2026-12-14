# ── Passo 28: Comparação visual — atenção bidirecional vs. causal ───────────
# 1. Reaproveita os embeddings manuais (6 x 3) da frase "the mad hatter poured more tea"
#    (Passo 19), o módulo SelfAttention(d_in=3, d_out=2) com semente 789 (Passo 26) e a
#    máscara causal triangular superior com -inf (Passo 27).
# 2. Calcula duas matrizes (6 x 6) de pesos a partir das mesmas pontuações Q @ K^T:
#    - Bidirecional (sem máscara): cada token enxerga toda a frase, inclusive o futuro.
#    - Causal (com máscara): o triângulo superior é zerado pelo softmax (-inf -> 0).
# 3. Reaproveita a função plotar_atencao() (Passo 24) para desenhar os dois mapas de calor
#    lado a lado (1 x 2), salva o comparativo em PNG, exibe o gráfico na tela quando há
#    suporte interativo e imprime a explicação sobre geração autoregressiva da esquerda
#    para a direita.

import os  # manipulação de arquivos e caminhos para salvar o gráfico comparativo

import matplotlib                # consulta do backend ativo (interativo vs. não interativo)
import matplotlib.pyplot as plt  # criação de subplots lado a lado, heatmaps e exibição
import torch                     # PyTorch: tensores, máscara triangular (triu), -inf e softmax
import torch.nn as nn            # módulos de redes neurais: nn.Module e nn.Linear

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

SEMENTE               = 789    # fixa o gerador aleatório para reproduzir os pesos dos Passos 26 e 27
DIMENSAO_SAIDA        = 2      # d_out = 2: projeta cada token de 3 para 2 dimensões
USAR_VIES_QKV         = False  # qkv_bias = False: projeções lineares puras (x @ W), sem viés
DESLOCAMENTO_DIAGONAL = 1      # diagonal=1: mantém a diagonal permitida e bloqueia apenas o futuro

TITULO_BIDIRECIONAL = "✗ Bidirecional (trapaceando)"  # título do painel esquerdo (sem máscara)
TITULO_CAUSAL       = "✓ Causal (sem espiar)"         # título do painel direito (com máscara causal)
MAPA_CORES          = "YlOrBr"                        # escala quente: amarelo -> laranja -> marrom
TAMANHO_FIGURA      = (9.0, 4.0)                      # largura e altura (em polegadas) para 2 painéis
ARQUIVO_GRAFICO     = "mapa_calor_bidirecional_vs_causal.png"  # PNG salvo na pasta do passo
DPI_GRAFICO         = 150                             # resolução da imagem salva em disco


class SelfAttention(nn.Module):
    """Módulo PyTorch de autoatenção escalada com projeções treináveis nn.Linear para Q, K e V."""

    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()  # sempre chamar primeiro em qualquer subclasse de nn.Module
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        """Calcula os vetores de contexto para a sequência x de formato (tokens, d_in)."""
        consultas = self.W_query(x)
        chaves    = self.W_key(x)
        valores   = self.W_value(x)

        pontuacoes = consultas @ chaves.T
        pesos = torch.softmax(pontuacoes / (chaves.shape[-1] ** 0.5), dim=-1)
        return pesos @ valores


def criar_embeddings_exemplo(valores=VALORES_EMBEDDINGS):
    """Cria o tensor (num_tokens, dimensao) com os embeddings manuais de demonstração."""
    return torch.tensor(valores, dtype=torch.float32)  # formato (6, 3): 6 tokens, 3 números cada


def criar_modulo_atencao(
    dimensao_entrada,
    dimensao_saida=DIMENSAO_SAIDA,
    qkv_bias=USAR_VIES_QKV,
    semente=SEMENTE,
):
    """Instancia o módulo SelfAttention com inicialização reproduzível dos pesos."""
    if semente is not None:
        torch.manual_seed(semente)  # garante a mesma inicialização de nn.Linear em toda execução
    return SelfAttention(dimensao_entrada, dimensao_saida, qkv_bias=qkv_bias)


def calcular_pontuacoes_atencao(sa, entradas):
    """Projeta consultas (Q) e chaves (K) com o módulo SelfAttention e calcula Q @ K^T."""
    consultas  = sa.W_query(entradas)  # (6, 2): o que cada token está procurando
    chaves     = sa.W_key(entradas)    # (6, 2): o que cada token anuncia sobre si
    pontuacoes = consultas @ chaves.T  # (6, 6): alinhamento bruto entre cada query e cada key
    return consultas, chaves, pontuacoes


def calcular_pesos_bidirecionais(pontuacoes, chaves, dim=-1):
    """Escala as pontuações por raiz(d_k) e aplica softmax sem máscara (tokens veem o futuro)."""
    d_k = chaves.shape[-1]  # 2 = dimensão de cada vetor de chave (key)
    return torch.softmax(pontuacoes / (d_k ** 0.5), dim=dim)


def criar_mascara_causal(tamanho_contexto, diagonal=DESLOCAMENTO_DIAGONAL):
    """Cria a matriz triangular superior (1 = futuro bloqueado, 0 = passado/presente permitido)."""
    return torch.triu(torch.ones(tamanho_contexto, tamanho_contexto), diagonal=diagonal)


def aplicar_mascara_causal(pontuacoes, mascara):
    """Substitui por -inf todas as pontuações marcadas como futuras (mascara == 1)."""
    return pontuacoes.masked_fill(mascara.bool(), -torch.inf)


def calcular_pesos_causais(pontuacoes_mascaradas, chaves, dim=-1):
    """Escala as pontuações mascaradas por raiz(d_k) e normaliza cada linha via softmax."""
    d_k = chaves.shape[-1]  # 2 = dimensão de cada vetor de chave (key)
    return torch.softmax(pontuacoes_mascaradas / (d_k ** 0.5), dim=dim)


def plotar_atencao(pesos, palavras, titulo, ax=None, mapa_cores=MAPA_CORES):
    """Mapa de calor de uma matriz de atenção: linhas = token que observa, colunas = token observado."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 4.0))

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


def criar_comparacao_mapas(
    pesos_bidirecionais,
    pesos_causais,
    palavras=PALAVRAS,
    titulo_bidirecional=TITULO_BIDIRECIONAL,
    titulo_causal=TITULO_CAUSAL,
    tamanho_figura=TAMANHO_FIGURA,
    mapa_cores=MAPA_CORES,
):
    """Desenha lado a lado os mapas de calor da atenção bidirecional e da atenção causal."""
    figura, eixos = plt.subplots(1, 2, figsize=tamanho_figura)
    plotar_atencao(pesos_bidirecionais, palavras, titulo_bidirecional, ax=eixos[0], mapa_cores=mapa_cores)
    plotar_atencao(pesos_causais, palavras, titulo_causal, ax=eixos[1], mapa_cores=mapa_cores)
    figura.tight_layout()
    return figura, eixos


def salvar_mapa_atencao(figura, caminho, dpi=DPI_GRAFICO):
    """Ajusta o layout e salva o gráfico comparativo em PNG no caminho informado."""
    figura.tight_layout()
    figura.savefig(caminho, dpi=dpi, bbox_inches="tight")
    return caminho


def backend_interativo():
    """Indica se o backend atual do matplotlib suporta abrir uma janela interativa."""
    backend = matplotlib.get_backend().lower()
    backends_nao_interativos = {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}
    return backend not in backends_nao_interativos


def exibir_resumo_comparacao(pesos_bidirecionais, pesos_causais, palavras=PALAVRAS):
    """Imprime o resumo quantitativo da comparação e a conclusão sobre geração autoregressiva."""
    total_celulas = pesos_bidirecionais.numel()
    ativas_bidirecional = int((pesos_bidirecionais > 0).sum().item())
    ativas_causal = int((pesos_causais > 0).sum().item())
    bloqueadas_causal = total_celulas - ativas_causal

    print(
        f"Bidirecional (trapaceando): {ativas_bidirecional}/{total_celulas} conexões ativas "
        f"(todos os tokens enxergam o futuro)"
    )
    print(
        f"Causal (sem espiar):        {ativas_causal}/{total_celulas} conexões ativas "
        f"({bloqueadas_causal} posições futuras zeradas)\n"
    )
    print(
        f"Token 1 ('{palavras[0]}'): peso em si mesmo sobe de "
        f"{pesos_bidirecionais[0, 0].item():.2f} -> {pesos_causais[0, 0].item():.2f}"
    )
    print(
        f"Token {len(palavras)} ('{palavras[-1]}'): última linha idêntica nos dois mapas "
        f"(diferença máxima = {(pesos_bidirecionais[-1] - pesos_causais[-1]).abs().max().item():.6f})\n"
    )
    print("O token 1 só consegue ver a si mesmo. O token 6 vê tudo. Esse triângulo é o motivo pelo qual")
    print("um LLM gera texto da esquerda para a direita, um token por vez.")


def executar(exibir=True, salvar=True):
    """Calcula atenção bidirecional vs. causal, plota lado a lado, salva em PNG e exibe o resumo."""
    entradas = criar_embeddings_exemplo()
    dimensao_entrada = entradas.shape[1]

    sa = criar_modulo_atencao(
        dimensao_entrada,
        dimensao_saida=DIMENSAO_SAIDA,
        qkv_bias=USAR_VIES_QKV,
        semente=SEMENTE,
    )
    _, chaves, pontuacoes = calcular_pontuacoes_atencao(sa, entradas)

    pesos_bidirecionais = calcular_pesos_bidirecionais(pontuacoes, chaves, dim=-1)

    tamanho_contexto = pontuacoes.shape[0]
    mascara = criar_mascara_causal(tamanho_contexto, diagonal=DESLOCAMENTO_DIAGONAL)
    pontuacoes_mascaradas = aplicar_mascara_causal(pontuacoes, mascara)
    pesos_causais = calcular_pesos_causais(pontuacoes_mascaradas, chaves, dim=-1)

    figura, eixos = criar_comparacao_mapas(
        pesos_bidirecionais,
        pesos_causais,
        palavras=PALAVRAS,
        titulo_bidirecional=TITULO_BIDIRECIONAL,
        titulo_causal=TITULO_CAUSAL,
        tamanho_figura=TAMANHO_FIGURA,
        mapa_cores=MAPA_CORES,
    )

    exibir_resumo_comparacao(pesos_bidirecionais, pesos_causais, palavras=PALAVRAS)

    caminho_grafico = None
    if salvar:
        caminho_grafico = os.path.join(DIRETORIO_BASE, ARQUIVO_GRAFICO)
        salvar_mapa_atencao(figura, caminho_grafico)
        print(f"\nMapa de calor comparativo salvo em: {caminho_grafico}")

    if exibir and backend_interativo():
        plt.show()
    else:
        plt.close(figura)

    return entradas, sa, pesos_bidirecionais, pesos_causais, figura, eixos, caminho_grafico


if __name__ == "__main__":
    executar()
