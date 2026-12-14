# Passo 34 — Função de Ativação `GELU` (e Comparação com `ReLU`)

No **Passo 33**, encapsulamos a normalização de camada na classe reutilizável `LayerNorm(nn.Module)`. Agora avançamos para a próxima peça fundamental dos blocos Transformer do nosso modelo GPT (configurado no **Passo 31**): a **função de ativação não linear `GELU`** (*Gaussian Error Linear Unit*). Neste passo, implementamos a classe reutilizável **`GELU(nn.Module)`** exatamente com a aproximação usada no GPT-2 e a plotamos lado a lado com a clássica **`ReLU`** para enxergar visualmente por que os LLMs modernos preferem a suavidade da GELU.

A ideia central combina três conceitos:

- **Suavidade e "gradiente vivo" logo à esquerda de zero (vs. *dying ReLU*):** a `ReLU` ($\max(0, x)$) tem um canto rígido em $x = 0$ e zera completamente qualquer entrada negativa — o que faz sua derivada virar exatamente `0` para todo $x < 0$, podendo "matar" neurônios durante o treinamento (*dying ReLU*). A `GELU`, por outro lado, é suave e diferenciável em todos os pontos e apresenta uma leve depressão negativa logo à esquerda de zero (em torno de $x \approx -0{,}75$, atingindo cerca de $-0{,}17$), mantendo um gradiente não nulo nessa região crítica para ajustes finos nos pesos.
- **Aproximação via `tanh` compatível com o GPT-2:** a definição matemática exata da GELU pondera $x$ pela função de distribuição acumulada (CDF) da normal padrão, $\text{GELU}(x) = x \cdot \Phi(x)$. Para acelerar o cálculo em GPU na época do lançamento do GPT-2, adotou-se a aproximação via tangente hiperbólica $\text{GELU}(x) \approx 0{,}5 \cdot x \cdot \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}}\left(x + 0{,}044715\,x^3\right)\right)\right)$, que implementamos aqui para manter fidelidade exata à arquitetura do GPT-2.
- **Módulo reutilizável sem parâmetros treináveis (operação elemento a elemento):** assim como `nn.ReLU`, `GELU(nn.Module)` não cria pesos nem vieses aprendíveis e opera independentemente sobre cada elemento do tensor de entrada — funcionando sem alterações em vetores 1D `(200,)` como o deste gráfico ou em tensores 3D `(batch, num_tokens, 4 * emb_dim)` dentro da rede *Feed-Forward* do GPT-2.

---

## O que o script faz

O arquivo [`passo34.py`](./passo34.py) implementa o módulo `GELU` e compara visualmente sua curva com a da `ReLU` no intervalo `[-3, 3]`, organizado em sete etapas principais:

1. **Definição da classe `GELU(nn.Module)`**
   - Implementa `forward(self, x)` com a fórmula da aproximação via `tanh` do GPT-2: `0.5 * x * (1 + torch.tanh(torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))))`, devolvendo um tensor de mesmo formato de `x`.

2. **Geração do domínio de entrada (`criar_entradas`)**
   - Cria `200` valores igualmente espaçados entre `-3.0` e `3.0` usando `torch.linspace(-3.0, 3.0, 200)` para traçar curvas contínuas e detalhadas em torno da origem.

3. **Instanciação e avaliação das ativações (`criar_ativacoes`, `avaliar_ativacoes`)**
   - Instancia `GELU()` e `nn.ReLU()` e aplica ambas sobre o mesmo tensor de entrada, retornando os pares `(rotulo, saida)` prontos para visualização.

4. **Visualização comparativa lado a lado (`plotar_comparacao_ativacoes`)**
   - Cria uma figura `(7.0, 3.0)` com `plt.subplots(1, 2, figsize=(7.0, 3.0))`, plota cada curva com espessura `lw=2`, adiciona eixos de referência em `x = 0` e `y = 0`, títulos (`GELU` e `ReLU`), rótulos (`x` e `f(x)`) e grade suave (`alpha=0.3`).

5. **Exibição da observação no terminal (`exibir_resultados`)**
   - Imprime a conclusão qualitativa que destaca a diferença visual à esquerda de zero entre a linha reta morta da `ReLU` e a depressão suave — o gradiente vivo — da `GELU`.

6. **Salvamento e exibição interativa (`salvar_grafico`, `backend_interativo`)**
   - Salva o comparativo em [`gelu_vs_relu.png`](./gelu_vs_relu.png) (`150` DPI) e abre a janela interativa do `matplotlib` quando o backend ativo suporta exibição gráfica (ou fecha a figura de forma limpa em ambientes *headless*).

7. **Orquestração (`executar`)**
   - Conecta todas as etapas e retorna `(entradas, ativacoes, resultados, figura, eixos, caminho_grafico)` para eventual reutilização ou inspeção interativa.

---

## Pré-requisitos

- **Python 3.8+** com as bibliotecas **`torch`** (PyTorch) e **`matplotlib`** instaladas (já configuradas no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo34`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo34.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo34.py
```

Ao executar no terminal do Windows, o script abre a janela interativa do `matplotlib` com os dois gráficos lado a lado e também salva a imagem em [`gelu_vs_relu.png`](./gelu_vs_relu.png).

### Saída esperada

```text
Observe a região logo à esquerda de zero. ReLU: linha reta morta. GELU: uma suave depressão.
Essa depressão é um gradiente vivo.

Gráfico comparativo salvo em: C:\Repo2026\MeuPriLLM\Passo34\gelu_vs_relu.png
```

![Comparação entre as funções de ativação GELU e ReLU](./gelu_vs_relu.png)

> **O que observar na saída:**
> - **A suave depressão negativa da `GELU` (entre $x \approx -2$ e $x = 0$):** enquanto a `ReLU` cai bruscamente para uma linha horizontal plana em `y = 0` para qualquer valor negativo, a `GELU` mergulha suavemente abaixo do eixo horizontal — atingindo seu ponto mínimo próximo de `x ≈ -0.75` com `f(x) ≈ -0.17` — antes de retornar suavemente a zero conforme `x` fica mais negativo. Isso significa que entradas levemente negativas não são descartadas abruptamente e continuam contribuindo com sinal e derivada não nulos durante o *backpropagation*.
> - **Transição suave em `x = 0`:** na `ReLU`, há uma quina (derivada descontínua) exatamente na origem (`0` à esquerda, `1` à direita). Na `GELU`, a derivada cresce de forma contínua e suave ao atravessar `x = 0` (onde $\text{GELU}(0) = 0$ e $\text{GELU}'(0) = 0{,}5$), facilitando o trabalho de otimizadores baseados em gradiente como o `AdamW` em redes profundas.
> - **Comportamento assintótico nos extremos:** para valores positivos grandes ($x \ge 2$), ambas as curvas praticamente coincidem com a reta identidade $f(x) \approx x$; para valores negativos grandes ($x \le -3$), ambas convergem para $0$. Toda a mágica acontece justamente na faixa intermediária perto de zero — exatamente onde a `LayerNorm` (**Passo 33**) mantém a maior parte das ativações concentradas (média `~0` e variância `~1`).
>
> **Por que isso importa:** sem uma função de ativação não linear, empilhar camadas lineares sucessivas colapsaria matematicamente em uma única transformação linear incapaz de aprender padrões complexos da linguagem. No GPT-2, a `GELU` é o coração da rede ***Feed-Forward*** presente em cada um dos `12` blocos Transformer — que expande cada vetor de `768` para `3.072` dimensões (`4 × emb_dim`), aplica `GELU()` e projeta de volta para `768`. Com `MultiHeadAttention` (**Passo 30**), `GPT_CONFIG_124M` (**Passo 31**), `LayerNorm` (**Passo 33**) e `GELU` (**Passo 34**) prontos, o próximo passo é montar a camada `FeedForward` e conectar tudo com as conexões residuais no `TransformerBlock`.

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `GELU` | Subclasse de `torch.nn.Module` que implementa a função de ativação GELU usando a aproximação via `tanh` do GPT-2. |
| `GELU.forward(x)` | Calcula $0{,}5 \cdot x \cdot \left(1 + \tanh\left(\sqrt{2/\pi}\left(x + 0{,}044715\,x^3\right)\right)\right)$ elemento a elemento, preservando o formato de `x`. |
| `criar_entradas(limite_inferior, limite_superior, num_pontos)` | Gera `200` pontos igualmente espaçados entre `-3.0` e `3.0` via `torch.linspace`. |
| `criar_ativacoes()` | Instancia e retorna a lista de funções comparadas: `[(GELU(), "GELU"), (nn.ReLU(), "ReLU")]`. |
| `avaliar_ativacoes(entradas, ativacoes)` | Aplica cada função de ativação sobre `entradas`, devolvendo os pares `(rotulo, saida)`. |
| `exibir_resultados()` | Imprime a conclusão qualitativa sobre o comportamento da `ReLU` e da `GELU` logo à esquerda de zero. |
| `plotar_comparacao_ativacoes(...)` | Desenha lado a lado (`1 × 2`) as curvas de `GELU` e `ReLU` com eixos de referência em `0` e grade suave. |
| `salvar_grafico(figura, caminho, dpi)` | Aplica `tight_layout()` e grava a figura comparativa em PNG no caminho especificado. |
| `backend_interativo()` | Verifica se o backend ativo do `matplotlib` suporta abertura de janela gráfica interativa. |
| `executar(exibir, salvar)` | Orquestra todo o fluxo do Passo 34, exibe a conclusão, salva o PNG e retorna `(entradas, ativacoes, resultados, figura, eixos, caminho_grafico)`. |
