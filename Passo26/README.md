# Passo 26 — Autoatenção Encapsulada em um Módulo PyTorch (`nn.Module` e `nn.Linear`)

No **Passo 25**, implementamos a autoatenção escalada com **Query**, **Key** e **Value** de forma explícita, criando manualmente três tensores `torch.nn.Parameter` (`W_query`, `W_key` e `W_value`) e multiplicando cada um pelas entradas com `@`. Neste passo, encapsulamos exatamente a mesma matemática dentro da classe **`SelfAttention`**, herdando de **`torch.nn.Module`** e substituindo as matrizes manuais por camadas **`nn.Linear`** — o formato idiomático e reutilizável usado em modelos PyTorch reais.

A ideia central combina três conceitos:

- **`nn.Module` e suas duas regras (`__init__` e `forward`):** `torch.nn.Module` é a classe base do PyTorch para qualquer componente que possua parâmetros aprendíveis. Toda subclasse segue duas regras simples: chamar `super().__init__()` e criar as camadas no método **`__init__`**, e descrever como a entrada se transforma em saída no método **`forward`**. Na hora de usar o módulo, chamamos `sa(entradas)` (em vez de `sa.forward(entradas)`), o que aciona automaticamente o `forward()`, o rastreamento de gradientes e os *hooks* internos do PyTorch.
- **`nn.Linear(d_in, d_out, bias=qkv_bias)` no lugar de `nn.Parameter` manual:** uma camada linear sem viés (`bias=False`) aplica exatamente a mesma projeção linear `x @ W` de formato `(tokens, d_in) -> (tokens, d_out)`, mas traz duas vantagens imediatas: usa uma inicialização de pesos calibrada pelo PyTorch (*Kaiming uniform*, centrada em zero em vez de números apenas positivos em `[0, 1)`), o que estabiliza o treinamento, e registra automaticamente os parâmetros com `requires_grad=True` para o otimizador atualizar via `sa.parameters()`.
- **Mesma matemática de atenção, pronta para compor e treinar:** dentro de `forward(self, x)`, os embeddings de entrada são projetados em `consultas`, `chaves` e `valores` via `self.W_query(x)`, `self.W_key(x)` e `self.W_value(x)`, seguidos por `consultas @ chaves.T`, escalonamento por `√d_k` (`chaves.shape[-1] ** 0.5`), normalização por linha com `torch.softmax(..., dim=-1)` e combinação final `pesos @ valores`.

---

## O que o script faz

O arquivo [`passo26.py`](./passo26.py) reaproveita os *embeddings* manuais do **Passo 19** e organiza a autoatenção escalada do **Passo 25** como um módulo PyTorch completo em cinco etapas principais:

1. **Definição da classe `SelfAttention(nn.Module)`**
   - Em `__init__(self, d_in, d_out, qkv_bias=False)`, executa `super().__init__()` e instancia as três camadas de projeção `self.W_query`, `self.W_key` e `self.W_value` com `nn.Linear(d_in, d_out, bias=qkv_bias)`.
   - Em `forward(self, x)`, recebe um tensor `x` de formato `(tokens, d_in)`, projeta `consultas`, `chaves` e `valores` para `(tokens, d_out)`, calcula `pontuacoes = consultas @ chaves.T` (`(tokens, tokens)`), aplica `torch.softmax(pontuacoes / (chaves.shape[-1] ** 0.5), dim=-1)` e retorna `pesos @ valores` (`(tokens, d_out)`).

2. **Construção dos *embeddings* de exemplo (`criar_embeddings_exemplo`)**
   - Monta o tensor `entradas` (`torch.float32`, formato `(6, 3)`) com os seis vetores 3D correspondentes a `["the", "mad", "hatter", "poured", "more", "tea"]`.

3. **Instanciação reproduzível do módulo (`criar_modulo_atencao`)**
   - Fixa `torch.manual_seed(789)` e devolve uma instância de `SelfAttention(dimensao_entrada=3, dimensao_saida=2, qkv_bias=False)`, garantindo que as camadas `nn.Linear` comecem sempre com os mesmos pesos iniciais.

4. **Execução da passagem direta (`executar`)**
   - Chama `sa(entradas)` (que invoca `SelfAttention.forward` através do mecanismo do `nn.Module`), produzindo os seis vetores de contexto `(6, 2)` já conectados ao grafo de diferenciação automática (*autograd*).

5. **Exibição e retorno (`exibir_resultados`, `executar`)**
   - Imprime no terminal os vetores de contexto gerados e retorna `(entradas, sa, vetores_contexto)` para eventual reutilização ou inspeção interativa (como inspecionar `list(sa.parameters())`).

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`torch`** (PyTorch) instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo26`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo26.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo26.py
```

### Saída esperada

```text
vetores de contexto (SelfAttention):
 tensor([[-0.0739,  0.0713],
        [-0.0748,  0.0703],
        [-0.0749,  0.0702],
        [-0.0760,  0.0685],
        [-0.0763,  0.0679],
        [-0.0754,  0.0693]], grad_fn=<MmBackward0>)
```

> **O que observar na saída:**
> - **Presença de `grad_fn=<MmBackward0>`:** diferente do **Passo 25** (em que usamos `requires_grad=False`), as camadas `nn.Linear` criam parâmetros treináveis por padrão (`requires_grad=True`). O atributo `grad_fn=<MmBackward0>` indica que o tensor de saída guarda o histórico da multiplicação de matrizes (`pesos @ valores`) no grafo de *autograd* do PyTorch, pronto para chamar `.backward()` durante o treinamento.
> - **Valores centrados perto de zero (positivos e negativos):** no **Passo 25**, `torch.rand` gerou pesos apenas no intervalo `[0, 1)`, produzindo vetores de contexto positivos em torno de `[0.30, 0.80]`. Aqui, `nn.Linear` inicializa cada peso de forma uniforme em $[-1/\sqrt{d_{\text{in}}},\, 1/\sqrt{d_{\text{in}}}]$ (cerca de `[-0.577, +0.577]` para `d_in = 3`), gerando saídas equilibradas perto de `0` (como `[-0.0739, 0.0713]` para `"the"`), o que evita explosão ou saturação de ativações em redes profundas.
> - **Formato `(6, 2)` e `18` parâmetros treináveis registrados:** o módulo continua mapeando `(6, 3) -> (6, 2)`, agora com `3` matrizes `(2, 3)` (`W_query`, `W_key`, `W_value` armazenam `.weight` transposto internamente em `nn.Linear`), totalizando `3 × 6 = 18` pesos aprendíveis (sem viés, pois `qkv_bias=False`) automaticamente descobertos por `sa.parameters()` e movíveis para a GPU com um único `sa.to(device)`.
>
> **Por que isso importa:** quase tudo em um LLM moderno — atenção causal, atenção multi-cabeças (*Multi-Head Attention*), blocos *Feed-Forward*, normalização de camada e o próprio modelo GPT inteiro — é construído encaixando subclasses de `nn.Module` umas dentro das outras como peças de LEGO. Com `SelfAttention` pronto neste formato, nos próximos passos bastará evoluir esta classe para adicionar a **máscara causal** (impedindo tokens de olharem para o futuro), ***dropout***, suporte a ***batches*** e **múltiplas cabeças de atenção**.

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `SelfAttention` | Subclasse de `torch.nn.Module` que encapsula a autoatenção escalada com projeções treináveis `Q`, `K` e `V`. |
| `SelfAttention.__init__(d_in, d_out, qkv_bias)` | Chama `super().__init__()` e cria as camadas `nn.Linear(d_in, d_out, bias=qkv_bias)` para `W_query`, `W_key` e `W_value`. |
| `SelfAttention.forward(x)` | Projeta `x` em `consultas`, `chaves` e `valores`, calcula pontuações escaladas por `raiz(d_k)`, aplica *softmax* linha a linha e retorna os vetores de contexto `(tokens, d_out)`. |
| `criar_embeddings_exemplo(valores)` | Converte a lista de coordenadas manuais em um tensor `torch.float32` com formato `(6, 3)`. |
| `criar_modulo_atencao(dimensao_entrada, dimensao_saida, qkv_bias, semente)` | Fixa `torch.manual_seed(semente)` e instancia `SelfAttention` com inicialização reproduzível. |
| `exibir_resultados(vetores_contexto)` | Imprime no terminal o tensor de vetores de contexto retornado pelo módulo `SelfAttention`. |
| `executar()` | Orquestra criação dos *embeddings*, instanciação de `SelfAttention`, passagem direta `sa(entradas)` e exibição dos resultados, retornando `(entradas, sa, vetores_contexto)`. |
