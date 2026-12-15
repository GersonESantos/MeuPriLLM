# Tensores no PyTorch — Fundamentos para LLMs

Este diretório introduz o conceito de **tensores** no PyTorch através do script [`tensor.py`](./tensor.py) e reúne as operações essenciais usadas na construção de um Large Language Model (LLM).

---

## Explicação do `tensor.py`

Um **tensor** é a estrutura de dados fundamental do PyTorch (semelhante a um array do NumPy, mas com suporte nativo a aceleração em GPU e diferenciação automática). O script [`tensor.py`](./tensor.py) demonstra, passo a passo, como os tensores crescem em dimensões e as primeiras manipulações usadas em redes neurais:

### 1. Dimensões dos Tensores (0D a 3D)

| Tipo | Código em `tensor.py` | `ndim` | `shape` | Onde aparece em IA / LLMs |
| --- | --- | --- | --- | --- |
| **Escalar (0D)** | `torch.tensor(7)` | `0` | `torch.Size([])` | Um único valor numérico, como o resultado final da função de perda (*loss*) ou a taxa de aprendizado (*learning rate*). |
| **Vetor (1D)** | `torch.tensor([1, 2, 3])` | `1` | `torch.Size([3])` | Uma sequência de IDs de tokens, um único vetor de embedding ou um vetor de viés (*bias*). |
| **Matriz (2D)** | `torch.tensor([[10, 20, 30], [40, 50, 60]])` | `2` | `torch.Size([2, 3])` | Um lote (*batch*) de frases tokenizadas (`2` frases × `3` tokens) ou a matriz de pesos de uma camada linear. |
| **Tensor 3D** | `torch.randn(2, 3, 4)` | `3` | `torch.Size([2, 3, 4])` | Formato clássico de entrada em Transformers: `(batch_size, seq_len, embedding_dim)` — aqui, `2` frases, `3` tokens por frase e `4` valores por embedding, inicializados com valores aleatórios de distribuição normal (`randn`). |

### 2. Operações Básicas Demonstradas

* **Remodelagem (`matriz.reshape(3, 2)`)**: reorganiza os mesmos 6 elementos de `(2, 3)` para `(3, 2)` sem alterar os dados. É a mesma ideia de `.view(3, 2)` (com a diferença de que `reshape` funciona mesmo quando o tensor não está contíguo na memória).
* **Multiplicação de Matrizes (`matriz @ matriz_reorganizada`)**: realiza o produto matricial `(2 × 3) @ (3 × 2)`, produzindo uma matriz `(2 × 2)`. O número de colunas da primeira matriz precisa coincidir com o número de linhas da segunda.
* **Seleção de Dispositivo (`.to(device)`)**: verifica com `torch.cuda.is_available()` se há uma GPU NVIDIA compatível com CUDA disponível; caso contrário, usa `"cpu"`, e move o tensor para esse dispositivo.

### Como executar

```bash
python tensor.py
```

---

## PyTorch em 12 Linhas (O Essencial para um LLM)

Quando a Priyanka diz que "isso é tudo o que você precisa aprender sobre PyTorch", ela está falando especificamente sobre **os comandos de manipulação de tensores necessários para acompanhar o notebook inteiro** — mostrados na célula **"PyTorch in twelve lines"** da sua captura de tela.

Na prática, um LLM inteiro (tokenização, embeddings, atenção, camadas lineares e treinamento) se resume a **12 operações básicas em tensores** + **2 conceitos extras**. Veja o que cada linha faz e onde você vai usá-la no projeto:

---

### 1. Criando o Tensor Base

```python
t = torch.tensor([[1., 2., 3.],
                  [4., 5., 6.]])
```

* Cria uma matriz (tensor 2D) com **2 linhas e 3 colunas** (`2 x 3`).
* O ponto após os números (`1.`) garante que sejam `float` (números decimais), que é o formato usado nos pesos das redes neurais.

---

### 2. Inspecionando e Fatiando (Slicing)

| Linha | O que faz | Saída neste exemplo | Onde aparece no LLM |
| --- | --- | --- | --- |
| `t.shape` | Mostra as dimensões do tensor (linhas, colunas). | `torch.Size([2, 3])` | **O tempo todo** — conferir dimensões evita 90% dos bugs de multiplicação de matrizes. |
| `t[1]` | Pega a linha de índice `1` (segunda linha, pois Python começa em `0`). | `tensor([4., 5., 6.])` | Pegar o embedding de um token específico na tabela. |
| `t[:, 0]` | `:` = todas as linhas; `0` = primeira coluna. | `tensor([1., 4.])` | Extrair uma coluna específica de probabilidades ou características. |
| `t.view(3, 2)` | Reorganiza os mesmos 6 números em uma grade `3 x 2` **sem copiar memória**. | Formato `torch.Size([3, 2])` | Dividir um tensor entre as múltiplas cabeças do *Multi-Head Attention*. |
| `t[0, 0].item()` | Extrai um único número de dentro do tensor e transforma em `float` puro do Python. | `1.0` | Imprimir o valor da função de perda (*loss*) no terminal ou salvar no gráfico do Matplotlib. |

---

### 3. Álgebra Linear (O Motor do Transformer)

| Linha | O que faz | Saída neste exemplo | Onde aparece no LLM |
| --- | --- | --- | --- |
| `t.T` | **Transposta:** troca linhas por colunas (`2 x 3` vira `3 x 2`). | Formato `torch.Size([3, 2])` | No cálculo da atenção: $K^T$ para multiplicar $Q \cdot K^T$. |
| `t @ t.T` | **Multiplicação de matrizes:** `(2x3) @ (3x2)` resulta em `(2x2)`. | Formato `torch.Size([2, 2])` | **A operação principal de toda IA:** camadas lineares ($X \cdot W$) e scores de atenção ($Q \cdot K^T$). |
| `t * 2` | **Multiplicação elemento a elemento:** multiplica cada número individualmente por 2. | Primeira linha: `tensor([2., 4., 6.])` | Escalonar os scores de atenção dividindo por $\sqrt{d_k}$ ou aplicar máscaras. |

---

### 4. Reduções e Probabilidades (A Saída do Modelo)

| Linha | O que faz | Saída neste exemplo | Onde aparece no LLM |
| --- | --- | --- | --- |
| `t.sum(dim=-1)` | Soma ao longo do **último eixo** (`dim=-1`, ou seja, soma cada linha). | `tensor([6., 15.])` | Calcular médias, variâncias (no *LayerNorm*) e a *Cross-Entropy Loss*. |
| `t.sum(dim=-1, keepdim=True)` | Faz a mesma soma, mas **mantém o eixo** para não perder o alinhamento de dimensões. | Formato `torch.Size([2, 1])` | Evitar erros de *broadcasting* ao dividir uma matriz pela soma de cada linha. |
| `torch.softmax(t, dim=-1)[0]` | Converte uma linha de números brutos (*logits*) em **probabilidades entre 0 e 1 que somam 1**. | `tensor([0.0900, 0.2447, 0.6652])` | Transformar a pontuação final do GPT na probabilidade de cada palavra do vocabulário ser a próxima. |
| `t.argmax(dim=-1)` | Retorna o **índice (posição)** do maior valor em cada linha. | `tensor([2, 2])` | Escolher o token mais provável na geração gulosa (*greedy decoding*) ou na classificação. |

---

### 5. Os 2 Conceitos Extras (No final do bloco)

1. **`torch.no_grad()`**: desliga o rastreamento de gradientes do *autograd*. Você usa isso quando o modelo está apenas **gerando texto (inferência)** ou sendo avaliado — economiza muita VRAM e acelera a execução, porque não há treinamento acontecendo.
2. **`.to(device)`**: move um tensor ou o modelo inteiro da memória RAM da CPU para a VRAM da GPU (`cuda`).

---

### Por que ela diz que isso basta?

Porque o PyTorch tem milhares de funções, mas a arquitetura GPT inteira é construída empilhando sempre essas mesmas operações:

1. Pegar embeddings (`t[indices]`) e remodelar cabeças (`view`).
2. Multiplicar matrizes (`@` e `.T`).
3. Normalizar e transformar em probabilidades (`sum`, `keepdim=True`, `softmax`).
4. Escolher o próximo token (`argmax` ou amostragem) e ler a perda (`item()`).

> *(Nota: Na transcrição gerada automaticamente pelo YouTube, "PyTorch" virou "pietorch", "tiktoken" virou "Tick token" e "tensor" virou "Tesla" por erro de reconhecimento de voz).*
