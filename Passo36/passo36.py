# ── Passo 36: Conexões residuais (Shortcut Connections) ─────────────────────
# 1. Reaproveita a função de ativação GELU (Passo 34) para manter o script
#    autocontido e define a rede profunda de demonstração ExampleDeepNetwork
#    (5 camadas Linear + GELU com tamanhos [3, 3, 3, 3, 3, 1]).
# 2. Instancia a mesma arquitetura duas vezes a partir da semente 123 — primeiro
#    sem atalhos (use_shortcut=False) e depois com conexões residuais
#    (use_shortcut=True, somando x + out sempre que os formatos coincidem).
# 3. Executa uma passagem direta e o backpropagation (perda MSE contra [[0.]])
#    em ambos os modelos e compara a magnitude média dos gradientes (|grad|) em
#    cada camada, evidenciando o desaparecimento do gradiente sem atalhos e o
#    fluxo saudável de sinal com conexões residuais.

import torch           # PyTorch: tensores, semente aleatória, autograd e operações da GELU
import torch.nn as nn  # módulos de redes neurais: nn.Module, nn.ModuleList, nn.Sequential, nn.Linear e nn.MSELoss

SEMENTE          = 123                 # fixa o gerador aleatório para iniciar ambas as redes com os mesmos pesos
TAMANHOS_CAMADAS = [3, 3, 3, 3, 3, 1]  # 5 camadas sequenciais: 3->3, 3->3, 3->3, 3->3 e 3->1
ENTRADA_EXEMPLO  = [[1.0, 0.0, -1.0]]  # tensor de entrada (1, 3) usado na demonstração do fluxo de gradientes
ALVO_EXEMPLO     = [[0.0]]             # alvo fictício (1, 1) para calcular a perda MSE e disparar o backward

ROTULO_SEM_ATALHOS = "SEM atalhos (use_shortcut=False):"
ROTULO_COM_ATALHOS = "COM atalhos (use_shortcut=True):"


class GELU(nn.Module):
    """Função de ativação GELU (aproximação via tanh utilizada no GPT-2, Passo 34)."""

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


class ExampleDeepNetwork(nn.Module):
    """Rede profunda de demonstração (5 camadas Linear + GELU) com atalhos residuais opcionais."""

    def __init__(self, layer_sizes, use_shortcut):
        super().__init__()  # sempre chamar primeiro em qualquer subclasse de nn.Module
        self.use_shortcut = use_shortcut
        # nn.ModuleList: lista Python reconhecida pelo PyTorch para rastrear os parâmetros de cada camada
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(layer_sizes[i], layer_sizes[i + 1]), GELU())
            for i in range(len(layer_sizes) - 1)
        ])

    def forward(self, x):
        """Propaga x pelas camadas em sequência, somando o atalho (x + out) quando ativo e compatível."""
        for layer in self.layers:
            saida_camada = layer(x)
            # conexão residual (atalho): soma a entrada de volta sempre que os formatos coincidirem
            if self.use_shortcut and x.shape == saida_camada.shape:
                x = x + saida_camada
            else:
                x = saida_camada
        return x


def criar_rede_exemplo(layer_sizes=TAMANHOS_CAMADAS, use_shortcut=False, semente=None):
    """Instancia ExampleDeepNetwork com os tamanhos fornecidos e semente aleatória opcional."""
    if semente is not None:
        torch.manual_seed(semente)
    return ExampleDeepNetwork(layer_sizes=layer_sizes, use_shortcut=use_shortcut)


def criar_entrada_e_alvo(entrada_valores=ENTRADA_EXEMPLO, alvo_valores=ALVO_EXEMPLO):
    """Cria os tensores float32 de entrada (1, 3) e alvo fictício (1, 1) para a demonstração."""
    entrada = torch.tensor(entrada_valores, dtype=torch.float32)
    alvo = torch.tensor(alvo_valores, dtype=torch.float32)
    return entrada, alvo


def calcular_gradientes(modelo, entrada, alvo):
    """Calcula a perda MSE contra `alvo`, executa .backward() e retorna a média de |grad| dos pesos."""
    modelo.zero_grad()
    perda = nn.MSELoss()(modelo(entrada), alvo)  # perda fictícia: distância quadrática até 0
    perda.backward()                             # backpropagation: calcula d(perda)/d(cada parâmetro)

    gradientes = []
    for nome, parametro in modelo.named_parameters():
        if "weight" in nome:
            # parametro.grad guarda o gradiente após .backward(); abs().mean() mede seu tamanho típico
            magnitude_media = parametro.grad.abs().mean().item()
            gradientes.append((nome, magnitude_media))

    return perda, gradientes


def exibir_gradientes(rotulo, gradientes):
    """Imprime o rótulo do experimento e a magnitude média |gradiente| de cada camada de pesos."""
    print(rotulo)
    for nome, magnitude_media in gradientes:
        print(f"   {nome:<22} média |gradiente| = {magnitude_media:.6f}")


def exibir_resultados(gradientes_sem_atalhos, gradientes_com_atalhos):
    """Exibe os gradientes das duas redes lado a lado na saída e a conclusão sobre o sinal na camada 0."""
    exibir_gradientes(ROTULO_SEM_ATALHOS, gradientes_sem_atalhos)
    print()
    exibir_gradientes(ROTULO_COM_ATALHOS, gradientes_com_atalhos)

    print(
        "\nObserve a camada 0. Sem atalhos, o gradiente dela é ~1000x menor "
        "que o da última camada."
    )
    print("Ela mal está aprendendo. Com atalhos, todas as camadas recebem um sinal real.")


def executar(layer_sizes=None, semente=SEMENTE):
    """Compara o fluxo de gradientes em ExampleDeepNetwork sem e com conexões residuais."""
    tamanhos = list(TAMANHOS_CAMADAS if layer_sizes is None else layer_sizes)
    entrada, alvo = criar_entrada_e_alvo()

    modelo_sem_atalhos = criar_rede_exemplo(
        layer_sizes=tamanhos,
        use_shortcut=False,
        semente=semente,
    )
    perda_sem_atalhos, gradientes_sem_atalhos = calcular_gradientes(
        modelo_sem_atalhos,
        entrada,
        alvo,
    )

    modelo_com_atalhos = criar_rede_exemplo(
        layer_sizes=tamanhos,
        use_shortcut=True,
        semente=semente,
    )
    perda_com_atalhos, gradientes_com_atalhos = calcular_gradientes(
        modelo_com_atalhos,
        entrada,
        alvo,
    )

    exibir_resultados(gradientes_sem_atalhos, gradientes_com_atalhos)
    return (
        entrada,
        alvo,
        modelo_sem_atalhos,
        perda_sem_atalhos,
        gradientes_sem_atalhos,
        modelo_com_atalhos,
        perda_com_atalhos,
        gradientes_com_atalhos,
    )


if __name__ == "__main__":
    executar()
