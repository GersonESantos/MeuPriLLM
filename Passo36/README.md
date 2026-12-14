# Passo 36 — Conexões Residuais (*Shortcut Connections*)

No **Passo 35**, construímos a rede *Feed-Forward* (`FeedForward`) do GPT-2 e confirmamos que ela preserva exatamente o formato `(batch, num_tokens, emb_dim)`. Antes de juntar todas as peças no `TransformerBlock` completo, falta responder a uma pergunta fundamental sobre redes neurais profundas: **como empilhar `12` blocos Transformer (ou dezenas deles em LLMs maiores) sem que o sinal de aprendizado desapareça antes de chegar às primeiras camadas?** Neste passo, respondemos a isso na prática com **conexões residuais** (também chamadas de *shortcut connections* ou *skip connections*), comparando o fluxo de gradientes durante o *backpropagation* em uma rede profunda de `5` camadas **sem atalhos** e **com atalhos**.

A ideia central combina três conceitos:

- **O problema do desaparecimento do gradiente (*vanishing gradient*):** durante o *backpropagation*, a regra da cadeia multiplica as derivadas locais de cada camada da saída de volta até a entrada. Quando essas derivadas são menores que `1` (algo comum em camadas lineares combinadas com ativações como `GELU`), multiplicar vários fatores pequenos em sequência faz o gradiente encolher exponencialmente — deixando as primeiras camadas quase sem sinal para atualizar seus pesos.
- **A "rodovia" do gradiente via soma residual ($y = x + F(x)$):** em vez de obrigar uma camada a aprender toda a transformação do zero ($y = F(x)$), uma conexão residual soma a própria entrada à saída da camada ($y = x + F(x)$). Pela regra da cadeia, a derivada em relação à entrada passa a ser $\frac{\partial y}{\partial x} = 1 + F'(x)$: mesmo que $F'(x)$ seja muito pequeno, o termo $+1$ garante um caminho desobstruído para que o gradiente atravesse dezenas de camadas sem desaparecer.
- **Compatibilidade dimensional e papel no bloco Transformer:** a soma `x + saida_camada` só pode ser aplicada quando entrada e saída têm exatamente o mesmo formato (`x.shape == saida_camada.shape`). Na rede de exemplo `[3, 3, 3, 3, 3, 1]`, os atalhos atuam nas `4` primeiras camadas (`3 -> 3`) e são automaticamente ignorados na última (`3 -> 1`). É exatamente por isso que `MultiHeadAttention` (**Passo 30**), `LayerNorm` (**Passo 33**) e `FeedForward` (**Passo 35**) foram projetadas para preservar o formato `(b, tokens, emb_dim)` em toda a pilha do GPT-2.

---

## O que o script faz

O arquivo [`passo36.py`](./passo36.py) mantém a execução completamente autocontida (reaproveitando `GELU` do **Passo 34**) e compara lado a lado os gradientes de duas redes idênticas — sem e com conexões residuais —, organizado em seis etapas principais:

1. **Constantes do experimento (`SEMENTE`, `TAMANHOS_CAMADAS`, `ENTRADA_EXEMPLO`, `ALVO_EXEMPLO`)**
   - Define `SEMENTE = 123` (garantindo os mesmos pesos iniciais nos dois modelos), a topologia de `5` camadas `TAMANHOS_CAMADAS = [3, 3, 3, 3, 3, 1]`, o vetor de entrada `[[1.0, 0.0, -1.0]]` e o alvo fictício `[[0.0]]`.

2. **Função de ativação `GELU(nn.Module)`**
   - Reaproveita exatamente a aproximação via `tanh` do **Passo 34** (`0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`), usada após cada projeção linear da rede de teste.

3. **Definição da rede `ExampleDeepNetwork(nn.Module)`**
   - Em `__init__(self, layer_sizes, use_shortcut)`, registra `5` blocos `nn.Sequential(nn.Linear(in, out), GELU())` dentro de um `nn.ModuleList` para que o PyTorch rastreie todos os parâmetros automaticamente.
   - Em `forward(self, x)`, percorre as camadas em sequência e soma `x = x + saida_camada` sempre que `self.use_shortcut` é `True` e `x.shape == saida_camada.shape`.

4. **Instanciação reproduzível e criação dos tensores (`criar_rede_exemplo`, `criar_entrada_e_alvo`)**
   - Reinicia `torch.manual_seed(123)` antes de criar o modelo sem atalhos (`use_shortcut=False`) e novamente antes do modelo com atalhos (`use_shortcut=True`), garantindo uma comparação estritamente justa a partir dos mesmos pesos iniciais.

5. **Cálculo dos gradientes por camada (`calcular_gradientes`)**
   - Zera gradientes anteriores, calcula a perda fictícia `nn.MSELoss()(modelo(entrada), alvo)`, executa `perda.backward()` e extrai `parametro.grad.abs().mean().item()` para cada matriz de pesos (`"weight" in nome`).

6. **Exibição comparativa e orquestração (`exibir_gradientes`, `exibir_resultados`, `executar`)**
   - Imprime as magnitudes médias dos gradientes das `5` camadas sem e com atalhos, destaca o impacto na camada `0` e retorna os tensores, modelos, perdas e gradientes calculados para eventual inspeção interativa.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`torch`** (PyTorch) instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo36`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo36.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo36.py
```

### Saída esperada

```text
SEM atalhos (use_shortcut=False):
   layers.0.0.weight      média |gradiente| = 0.000202
   layers.1.0.weight      média |gradiente| = 0.000120
   layers.2.0.weight      média |gradiente| = 0.000715
   layers.3.0.weight      média |gradiente| = 0.001399
   layers.4.0.weight      média |gradiente| = 0.005050

COM atalhos (use_shortcut=True):
   layers.0.0.weight      média |gradiente| = 0.221698
   layers.1.0.weight      média |gradiente| = 0.206941
   layers.2.0.weight      média |gradiente| = 0.328970
   layers.3.0.weight      média |gradiente| = 0.266573
   layers.4.0.weight      média |gradiente| = 1.325854

Observe a camada 0. Sem atalhos, o gradiente dela é ~1000x menor que o da última camada.
Ela mal está aprendendo. Com atalhos, todas as camadas recebem um sinal real.
```

> **O que observar na saída:**
> - **Colapso progressivo sem atalhos (`0.005050` $\to$ `0.000202`):** na rede sem conexões residuais, o gradiente já nasce pequeno na camada de saída (`layers.4.0.weight = 0.005050`) e cai cerca de **`25×`** ao recuar apenas `4` camadas até `layers.0.0.weight = 0.000202` (chegando a `0.000120` na camada `1`). Em um LLM com `12`, `24` ou `96` camadas, esse decaimento rapidamente se aproximaria de zero, congelando as camadas iniciais.
> - **Salto de mais de `1.000×` na camada `0` com atalhos (`0.000202` $\to$ `0.221698`):** com exatamente os mesmos pesos iniciais (semente `123`), bastou ativar `x = x + saida_camada` nas camadas compatíveis para o gradiente médio de `layers.0.0.weight` saltar para **`0.221698`** — aproximadamente **`1.098×` maior** que na versão sem atalhos — e manter-se estável na casa de `0.20`–`0.33` em todas as camadas intermediárias (`layers.0` a `layers.3`).
> - **Por que `nn.ModuleList` em vez de uma lista Python comum:** armazenar as camadas em uma `list` comum faria `modelo.named_parameters()` ignorá-las (nem seriam otimizadas nem movidas com `.to(device)`). Usar `nn.ModuleList` registra cada `nn.Sequential` como submódulo oficial do `nn.Module`, gerando os nomes hierárquicos `layers.0.0.weight` até `layers.4.0.weight` (onde o primeiro índice é a posição no `ModuleList` e o segundo é o índice `0` do `nn.Linear` dentro do `nn.Sequential`).
>
> **Por que isso importa:** sem conexões residuais, arquiteturas profundas como ResNets e Transformers simplesmente não convergem de maneira estável. No GPT-2, **cada** um dos `12` blocos Transformer utiliza **duas** conexões residuais: uma em volta da atenção multicabeças (`x = x + drop(att(norm1(x)))`) e outra em volta da rede *Feed-Forward* (`x = x + drop(ff(norm2(x)))`). Agora que todas as peças fundamentais — `MultiHeadAttention` (**Passo 30**), `GPT_CONFIG_124M` (**Passo 31**), `LayerNorm` (**Passo 33**), `GELU` (**Passo 34**), `FeedForward` (**Passo 35**) e conexões residuais (**Passo 36**) — estão construídas e validadas, estamos prontos para montar o **`TransformerBlock`** completo no próximo passo.

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `GELU` | Subclasse de `torch.nn.Module` (Passo 34) que aplica a aproximação via `tanh` da função de ativação GELU elemento a elemento. |
| `ExampleDeepNetwork` | Subclasse de `torch.nn.Module` que empilha `5` camadas `Linear + GELU` com suporte opcional a conexões residuais (`use_shortcut`). |
| `ExampleDeepNetwork.__init__(layer_sizes, use_shortcut)` | Armazena `use_shortcut` e registra em `self.layers` (`nn.ModuleList`) os blocos sequenciais `nn.Linear + GELU` para cada par consecutivo em `layer_sizes`. |
| `ExampleDeepNetwork.forward(x)` | Propaga `x` por cada camada em `self.layers`, somando `x + saida_camada` sempre que `use_shortcut=True` e os formatos coincidem. |
| `criar_rede_exemplo(layer_sizes, use_shortcut, semente)` | Instancia `ExampleDeepNetwork` com a arquitetura informada, fixando opcionalmente `torch.manual_seed(semente)` antes da criação. |
| `criar_entrada_e_alvo(entrada_valores, alvo_valores)` | Constrói os tensores `float32` de entrada `(1, 3)` e alvo fictício `(1, 1)` usados no cálculo da perda MSE. |
| `calcular_gradientes(modelo, entrada, alvo)` | Zera gradientes, calcula `nn.MSELoss()(modelo(entrada), alvo)`, executa `.backward()` e retorna `(perda, gradientes)` com a média de `\|grad\|` dos pesos. |
| `exibir_gradientes(rotulo, gradientes)` | Imprime o cabeçalho do experimento seguido do nome e da magnitude média de gradiente de cada camada de pesos. |
| `exibir_resultados(gradientes_sem_atalhos, gradientes_com_atalhos)` | Exibe os dois blocos comparativos (sem e com atalhos) e a conclusão sobre o gradiente da camada `0`. |
| `executar(layer_sizes, semente)` | Orquestra os dois experimentos com a mesma semente inicial, imprime o comparativo e retorna tensores, modelos, perdas e gradientes calculados. |
