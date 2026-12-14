# ── Passo 33: Normalização de camada reutilizável (LayerNorm) ────────────────
# 1. Reaproveita o lote aleatório (2, 5) e a camada Linear(5, 6) + ReLU com semente 123
#    do Passo 32 para gerar exatamente a mesma saída bruta (2, 6).
# 2. Encapsula a normalização de camada na classe reutilizável LayerNorm(nn.Module),
#    adicionando estabilidade numérica (eps = 1e-5), variância populacional (unbiased=False,
#    compatível com o GPT-2) e dois parâmetros treináveis (scale e shift).
# 3. Instancia LayerNorm(emb_dim=6), normaliza a saída bruta e exibe o tensor resultante
#    junto às médias (~0) e variâncias por linha (ligeiramente abaixo de 1 por causa do eps).

import torch           # PyTorch: tensores, média, variância, raiz quadrada e semente aleatória
import torch.nn as nn  # módulos de redes neurais: nn.Module, nn.Parameter, nn.Sequential, nn.Linear e nn.ReLU

SEMENTE          = 123   # fixa o gerador aleatório para reproduzir exatamente a saída do Passo 32
NUM_EXEMPLOS     = 2     # quantidade de exemplos (linhas) no lote de demonstração
DIMENSAO_ENTRADA = 5     # número de características (features) de entrada por exemplo
DIMENSAO_SAIDA   = 6     # número de características (features) de saída da camada Linear (emb_dim)
EPSILON          = 1e-5  # constante minúscula somada à variância para nunca dividir por zero


class LayerNorm(nn.Module):
    """Camada reutilizável de Layer Normalization compatível com GPT-2 (com scale e shift treináveis)."""

    def __init__(self, emb_dim, eps=EPSILON):
        super().__init__()  # sempre chamar primeiro em qualquer subclasse de nn.Module
        self.eps   = eps                                   # constante minúscula para nunca dividir por zero
        self.scale = nn.Parameter(torch.ones(emb_dim))     # treinável: começa em 1 ("sem alteração")
        self.shift = nn.Parameter(torch.zeros(emb_dim))    # treinável: começa em 0 ("sem alteração")

    def forward(self, x):                                  # x: (..., emb_dim) — funciona com qualquer formato inicial
        """Normaliza o último eixo de x para média ~0 e variância ~1 e aplica scale/shift aprendíveis."""
        media = x.mean(dim=-1, keepdim=True)
        # unbiased=False: divide por n, não por n-1 (corresponde exatamente ao GPT-2)
        variancia = x.var(dim=-1, keepdim=True, unbiased=False)
        x_normalizado = (x - media) / torch.sqrt(variancia + self.eps)
        return self.scale * x_normalizado + self.shift     # mesmo formato de x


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
    return nn.Sequential(nn.Linear(dimensao_entrada, dimensao_saida), nn.ReLU())


def criar_layer_norm(emb_dim=DIMENSAO_SAIDA, eps=EPSILON):
    """Instancia a camada reutilizável LayerNorm para vetores de dimensão `emb_dim`."""
    return LayerNorm(emb_dim=emb_dim, eps=eps)


def calcular_estatisticas_por_linha(tensor, dim=-1, unbiased=False):
    """Calcula média e variância ao longo do último eixo (padrão unbiased=False, como no GPT-2)."""
    media = tensor.mean(dim=dim)
    variancia = tensor.var(dim=dim, unbiased=unbiased)
    return media, variancia


def exibir_resultados(saida_normalizada):
    """Imprime o tensor normalizado e as médias/variâncias por linha sem rastreamento de gradientes."""
    media, variancia = calcular_estatisticas_por_linha(saida_normalizada, dim=-1, unbiased=False)

    # sci_mode=False evita notação científica (imprime 0.0000 em vez de 1e-08 nos tensores)
    torch.set_printoptions(sci_mode=False)
    print("saída normalizada (LayerNorm):\n", saida_normalizada)
    # detach(): não precisamos de gradientes apenas para exibir os valores no terminal
    print("\nmédia:", media.detach().tolist())
    print(
        "var:  ",
        variancia.detach().tolist(),
        "  (ligeiramente abaixo de 1 por causa do eps)",
    )


def executar(semente=SEMENTE):
    """Reproduz a saída bruta do Passo 32, aplica LayerNorm(emb_dim=6) e exibe as métricas."""
    if semente is not None:
        # Fixa a semente uma única vez antes da entrada e da camada para reproduzir o Passo 32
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

    ln = criar_layer_norm(emb_dim=DIMENSAO_SAIDA, eps=EPSILON)
    saida_normalizada = ln(saida_bruta)  # (2, 6) -> (2, 6), com scale=1 e shift=0 iniciais

    exibir_resultados(saida_normalizada)
    return lote_exemplo, camada, saida_bruta, ln, saida_normalizada


if __name__ == "__main__":
    executar()
