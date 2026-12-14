# Teste de Treinamento Básico com `PyTorch`

Este diretório contém um exemplo simples em Python ([`PyTorch.py`](./PyTorch.py)) demonstrando os blocos fundamentais do **PyTorch** usados no treinamento de redes neurais e LLMs: seleção automática de GPU (`cuda`), criação de um modelo, geração de tensores e execução de um passo completo de treinamento (*forward*, *loss*, *backward* e *step*).

## Pré-requisitos

- Python 3.10+
- Biblioteca `torch` instalada:

**Com suporte a GPU NVIDIA (CUDA — recomendado no Windows):**

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
```

**Somente CPU:**

```powershell
python -m pip install torch
```

*(Opcional)* Para evitar o aviso `Failed to initialize NumPy` caso o `numpy` ainda não esteja instalado:

```powershell
python -m pip install numpy
```

## Como executar

No diretório `PyTorch`, execute:

```powershell
cd C:\Repo2026\MeuPriLLM\PyTorch
python .\PyTorch.py
```

Para confirmar também a versão do PyTorch e o nome da GPU reconhecida:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0))"
```

> **Atenção:** nunca nomeie o script como `torch.py`, pois o Python tentará importar o próprio arquivo em vez da biblioteca instalada, gerando erro de importação circular.

## Explicação do código

```python
import torch
import torch.nn as nn

# 1. Define o dispositivo (usa GPU se disponível)
device = "cuda" if torch.cuda.is_available() else "cpu"

# 2. Cria uma camada linear simples (entrada de 4 valores -> saída de 2)
modelo = nn.Linear(4, 2).to(device)
otimizador = torch.optim.AdamW(modelo.parameters(), lr=0.01)
criterio = nn.MSELoss()

# 3. Dados fictícios (tensores)
x = torch.randn(3, 4, device=device)  # lote de 3 exemplos
alvo = torch.randn(3, 2, device=device)

# 4. Passo de treinamento (forward -> loss -> backward -> step)
previsao = modelo(x)
perda = criterio(previsao, alvo)

otimizador.zero_grad()  # zera gradientes antigos
perda.backward()        # calcula novos gradientes (autograd)
otimizador.step()       # atualiza os pesos do modelo

print(f"Perda: {perda.item():.4f} | Dispositivo: {device}")
```

### Passo a passo

1. **`import torch` e `import torch.nn as nn`**  
   Importa o núcleo do PyTorch (tensores, operações matemáticas, GPU e *autograd*) e o submódulo `nn` (*neural networks*), que reúne camadas, modelos e funções de perda.

2. **`device = "cuda" if torch.cuda.is_available() else "cpu"`**  
   Verifica se há uma GPU NVIDIA compatível com CUDA disponível. Se houver, usa `"cuda"`; caso contrário, executa normalmente na `"cpu"`.

3. **`modelo = nn.Linear(4, 2).to(device)`**  
   Cria uma camada linear totalmente conectada ($y = xW^T + b$) que recebe vetores de **4** valores e produz **2** valores de saída (totalizando 8 pesos + 2 vieses = 10 parâmetros treináveis inicializados aleatoriamente). O método `.to(device)` move os parâmetros do modelo para a GPU (ou CPU).

4. **`otimizador = torch.optim.AdamW(modelo.parameters(), lr=0.01)`**  
   Configura o otimizador **AdamW** (padrão no treinamento de LLMs modernos) para atualizar os parâmetros de `modelo` com taxa de aprendizado (*learning rate*) `lr=0.01`.

5. **`criterio = nn.MSELoss()`**  
   Define a função de perda **MSE** (*Mean Squared Error* / Erro Quadrático Médio), que mede quão distante a previsão do modelo está do valor esperado (`alvo`).

6. **`x = torch.randn(3, 4, device=device)` e `alvo = torch.randn(3, 2, device=device)`**  
   Gera tensores aleatórios com distribuição normal padrão diretamente no mesmo `device` do modelo:
   - `x`: lote (*batch*) com **3 exemplos**, cada um com **4 características** (formato `3x4`).
   - `alvo`: saída esperada para os **3 exemplos**, cada um com **2 valores** (formato `3x2`).
   > Modelo e tensores precisam estar sempre no mesmo dispositivo (`cuda` ou `cpu`) para evitar erros de execução.

7. **`previsao = modelo(x)` (*Forward pass*)**  
   Passa o lote `x` pela camada linear e gera as previsões de formato `3x2`.

8. **`perda = criterio(previsao, alvo)` (Cálculo da *loss*)**  
   Compara `previsao` com `alvo` usando o MSE e retorna um tensor escalar representando o erro atual do modelo.

9. **`otimizador.zero_grad()`**  
   Zera os gradientes armazenados nos parâmetros do modelo. No PyTorch, os gradientes são acumulados por padrão a cada chamada de `.backward()`, então zerá-los antes evita misturar gradientes de iterações diferentes.

10. **`perda.backward()` (*Backpropagation*)**  
    Usa o motor de diferenciação automática (**autograd**) do PyTorch para calcular o gradiente da `perda` em relação a cada peso e viés do modelo.

11. **`otimizador.step()`**  
    Aplica a regra de atualização do `AdamW` usando os gradientes calculados, ajustando os pesos do modelo na direção que reduz a perda.

12. **`print(f"Perda: {perda.item():.4f} | Dispositivo: {device}")`**  
    Extrai o número escalar do tensor `perda` com `.item()`, formata com 4 casas decimais e imprime qual dispositivo foi utilizado.

### Resumo do ciclo de treinamento

| Etapa | Código | O que faz |
|---|---|---|
| 1. *Forward* | `previsao = modelo(x)` | Calcula a saída do modelo a partir da entrada |
| 2. *Loss* | `perda = criterio(previsao, alvo)` | Mede o erro entre a previsão e o alvo |
| 3. *Zero grad* | `otimizador.zero_grad()` | Limpa gradientes de passos anteriores |
| 4. *Backward* | `perda.backward()` | Calcula os gradientes via *autograd* |
| 5. *Step* | `otimizador.step()` | Atualiza os pesos do modelo |

## Saída esperada

```text
Perda: 2.9229 | Dispositivo: cuda
```

> O valor da `Perda` muda a cada execução porque os pesos iniciais da camada `nn.Linear` e os tensores `x` e `alvo` são gerados aleatoriamente. Se não houver GPU NVIDIA com CUDA configurada, o campo `Dispositivo` exibirá `cpu`.
