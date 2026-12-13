# Passo 02 — Configuração de dispositivo, velocidade e memória

Este passo prepara a base de execução em PyTorch que será usada nas próximas etapas do projeto: seleção automática de hardware (GPU ou CPU), controle de velocidade de treino e limpeza de memória entre modelos grandes.

## O que o `passo02.py` faz

1. **Seleção automática de dispositivo (`pick_device()`)**
   - Escolhe o melhor hardware disponível na seguinte ordem:
     1. **`cuda`** — GPU NVIDIA com CUDA disponível.
     2. **`mps`** — GPU Apple Silicon (somente com PyTorch `>= 2.9`, para evitar instabilidades numéricas de versões anteriores).
     3. **`cpu`** — fallback padrão caso nenhuma GPU compatível seja encontrada.
   - Armazena o resultado na variável global `device`.

2. **Controle de velocidade (`FAST`)**
   - `FAST = True`: executa treinos mais curtos, ideal para testes rápidos e validação do fluxo.
   - `FAST = False`: executa o treino completo, com melhores resultados e maior tempo de processamento.

3. **Limpeza de memória (`free()`)**
   - Modelos de ~124M parâmetros ocupam cerca de 650 MB apenas para os pesos, e o treino exige várias vezes essa memória (gradientes, otimizador e ativações).
   - A função `free()` força a coleta de lixo do Python (`gc.collect()`) e libera o cache de VRAM da GPU (`torch.cuda.empty_cache()` ou `torch.mps.empty_cache()`). Deve ser chamada após `del modelo`.

4. **Execução direta vs. importação (`if __name__ == "__main__":`)**
   - Ao executar o arquivo diretamente, ele exibe o hardware detectado (incluindo nome da GPU e VRAM em GB quando em CUDA), o modo `FAST` atual e o aviso de gerenciamento de memória.
   - Ao importar `device`, `FAST` ou `free` em outros scripts, nenhuma mensagem é impressa automaticamente.

## Pré-requisitos

- Ambiente virtual configurado no **Passo 01** com `torch` instalado (preferencialmente com suporte a CUDA).

## Como executar

Com o ambiente virtual já ativado no PowerShell:

```powershell
cd C:\Repo2026\MeuPriLLM\Passo02
python passo02.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
cd C:\Repo2026\MeuPriLLM\Passo02
..\Passo01\.venv\Scripts\python.exe passo02.py
```

## Exemplo de saída esperada

```text
Executando em: cuda ✅ (NVIDIA GeForce RTX 4090 — 24.0 GB)
Modo FAST:     True  (altere a variável FAST no topo do arquivo se quiser mudar)

💾 Cada modelo de 124M parâmetros ocupa ~650 MB, e o treino exige várias vezes
   isso. Usaremos free() ao terminar com cada modelo para liberar memória.
```

## Reaproveitando nos próximos passos

Como as definições ficam no nível do módulo, outros passos podem reutilizar diretamente:

```python
from passo02 import device, FAST, free

# Após finalizar o uso de um modelo grande:
del modelo
free()
```
