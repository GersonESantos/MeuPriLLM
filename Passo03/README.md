# Passo 03 — Referência Rápida de Tensores no PyTorch

Guia de bolso com as operações fundamentais de tensores no **PyTorch** que aparecem repetidamente na construção e no treinamento de LLMs.

## 🎯 Objetivo

Demonstrar, a partir de um tensor 2-D simples (`2 x 3`), como inspecionar formatos, indexar elementos, multiplicar matrizes, calcular probabilidades e remodelar tensores — além de apresentar `torch.no_grad()` e `.to(device)`.

## 📁 Arquivos

- `Passo03.py` — Script independente que executa a referência rápida e imprime a saída de cada operação.

## ▶️ Como executar

Com o ambiente virtual (`.venv`) ativado na pasta `Passo03`:

```powershell
python Passo03.py
```

## 🧠 Operações demonstradas

Tensor base utilizado no exemplo:

```python
t = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])
```

| Operação | Resultado | O que faz | Onde aparece em LLMs |
| :--- | :--- | :--- | :--- |
| `t.shape` | `torch.Size([2, 3])` | Mostra as dimensões (`linhas, colunas`) | Verificar dimensões de batches, tokens e embeddings |
| `t[1]` | `tensor([4., 5., 6.])` | Seleciona a 2ª linha (índice começa em `0`) | Acessar exemplos ou posições específicas |
| `t[:, 0]` | `tensor([1., 4.])` | Todas as linhas (`:`), coluna `0` | Fatiar características ou passos de tempo |
| `t.T.shape` | `torch.Size([3, 2])` | Transpõe linhas e colunas | Alinhar matrizes no mecanismo de atenção (`Q @ K.T`) |
| `(t @ t.T).shape` | `torch.Size([2, 2])` | Multiplicação de matrizes (`@`) | Camadas lineares e cálculo de atenção |
| `(t * 2)[0]` | `tensor([2., 4., 6.])` | Multiplicação elemento a elemento (`*`) | Escalonamento de pesos e ativações |
| `t.sum(dim=-1)` | `tensor([6., 15.])` | Soma ao longo do último eixo (por linha) | Normalizações e agregações |
| `t.sum(dim=-1, keepdim=True).shape` | `torch.Size([2, 1])` | Mantém o eixo após a redução | Permitir *broadcasting* seguro em divisões/normalizações |
| `torch.softmax(t, dim=-1)[0]` | `tensor([0.0900, 0.2447, 0.6652])` | Converte pontuações (*logits*) em probabilidades que somam `1` | Distribuição de probabilidade do próximo token e pesos de atenção |
| `t.argmax(dim=-1)` | `tensor([2, 2])` | Retorna o índice do maior valor em cada linha | Decodificação *greedy* (escolher o token mais provável) |
| `t.view(3, 2).shape` | `torch.Size([3, 2])` | Remodela o tensor sem copiar dados na memória | Separar e recombinar cabeças de atenção (*multi-head attention*) |
| `t[0, 0].item()` | `1.0` | Extrai um único valor como `float` nativo do Python | Registrar valores de *loss* em logs |

## 📌 Conceitos extras para os próximos passos

- **`torch.no_grad()`**: desativa o cálculo e o rastreamento de gradientes. Economiza memória e acelera a execução quando estamos apenas gerando texto ou avaliando o modelo (inferência), sem treinar.
- **`.to(device)`**: move tensores ou modelos para o dispositivo selecionado no Passo 02 (`cuda`, `mps` ou `cpu`). Tensores que interagem em uma operação precisam estar no mesmo dispositivo.

## 💻 Saída esperada

```text
shape         torch.Size([2, 3])
t[1]          tensor([4., 5., 6.])
t[:, 0]       tensor([1., 4.])
t.T           torch.Size([3, 2])
t @ t.T       torch.Size([2, 2])
t * 2         tensor([2., 4., 6.])
sum(dim=-1)   tensor([ 6., 15.])
keepdim       torch.Size([2, 1])
softmax       tensor([0.0900, 0.2447, 0.6652])
argmax        tensor([2, 2])
view          torch.Size([3, 2])
item()        1.0

📌 Mais duas ideias essenciais nos próximos passos:
   torch.no_grad() -> desativa o rastreamento de gradientes (mais rápido ao apenas prever)
   .to(device)     -> move tensores ou modelos para a GPU/CPU definida no Passo 02
```
