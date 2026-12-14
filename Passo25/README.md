# Passo 25 — Autoatenção Escalada com Query, Key e Value (Q, K, V)

No **Passo 24**, visualizamos a matriz de atenção sem pesos aprendidos em um mapa de calor e notamos a sua limitação: comparando *embeddings* crus diretamente, cada token tende a olhar principalmente para si mesmo e o modelo não tem nenhum parâmetro para aprender relações linguísticas. Neste passo, damos o salto para a **autoatenção com pesos treináveis (*Scaled Dot-Product Attention*)**, projetando os seis tokens de *"the mad hatter poured more tea"* em três papéis distintos (**Query**, **Key** e **Value**), dividindo as pontuações por `√d_k` antes do *softmax* e combinando os valores para produzir os vetores de contexto.

A ideia central combina três conceitos:

- **Projeção em três papéis aprendíveis (`Query`, `Key`, `Value`):** em vez de comparar os *embeddings* brutos `(6, 3)`, multiplicamos `entradas` por três matrizes de pesos `(3, 2)` — `W_query`, `W_key` e `W_value` (criadas com `torch.nn.Parameter` e `torch.manual_seed(123)` para reprodutibilidade). Cada token passa a vestir três chapéus de formato `(6, 2)`: **Query (`Q`)** (*"o que estou procurando?"*), **Key (`K`)** (*"o que anuncio sobre mim?"*) e **Value (`V`)** (*"o que de fato contribuo?"*).
- **Escalonamento por `√d_k` (`pontuacoes / (d_k ** 0.5)`):** à medida que os vetores ficam maiores, seus produtos escalares crescem em magnitude. Entrar com números muito grandes no *softmax* faz a distribuição saturar (um peso perto de `1.0` e o restante próximo de `0.0`), o que mata os gradientes e trava o treinamento. Dividir as pontuações pela raiz quadrada da dimensão das chaves (`d_k = keys.shape[-1]`) mantém os valores em uma faixa numericamente estável — daí o nome ***Scaled Dot-Product Attention***.
- **Os mesmos três estágios, agora sobre `Q`, `K` e `V`:** repetimos exatamente o fluxo do **Passo 23**, mas comparando **Consultas com Chaves** (`consultas @ chaves.T` → `(6, 6)`), aplicando a escala e o *softmax* por linha (`torch.softmax(..., dim=-1)` → `(6, 6)`) e misturando os **Valores** (`pesos @ valores` → `(6, 2)`). A dimensão dos vetores de contexto (`d_out = 2`) passa a ser independente da dimensão de entrada (`d_in = 3`).

---

## O que o script faz

O arquivo [`passo25.py`](./passo25.py) reaproveita os *embeddings* manuais do **Passo 19**, projeta os tokens nos espaços `Q`, `K` e `V` e executa a autoatenção escalada completa em oito etapas principais:

1. **Construção dos *embeddings* de exemplo (`criar_embeddings_exemplo`)**
   - Monta o tensor `entradas` (`torch.float32`, formato `(6, 3)`) com os seis vetores 3D correspondentes a `["the", "mad", "hatter", "poured", "more", "tea"]`.

2. **Inicialização das matrizes de projeção (`criar_pesos_qkv`)**
   - Fixa `torch.manual_seed(123)` e cria `w_query`, `w_key` e `w_value` como `torch.nn.Parameter(torch.rand(3, 2), requires_grad=False)` (com `requires_grad=False` apenas porque estamos inspecionando os números sem treinar ainda).

3. **Projeção nos espaços de Query, Key e Value (`projetar_qkv`)**
   - Calcula `consultas = entradas @ w_query`, `chaves = entradas @ w_key` e `valores = entradas @ w_value`, transformando `(6, 3)` em três matrizes `(6, 2)`.

4. **Cálculo das pontuações brutas (`calcular_pontuacoes_atencao`)**
   - Executa `consultas @ chaves.T` (`(6, 2) @ (2, 6) -> (6, 6)`), medindo o alinhamento entre a consulta de cada token e a chave de todos os tokens.

5. **Escalonamento por `√d_k` (`escalar_pontuacoes`)**
   - Obtém `d_k = chaves.shape[-1]` (`2`) e divide toda a matriz de pontuações por `d_k ** 0.5` (`√2`), protegendo o *softmax* contra saturação.

6. **Normalização linha a linha via *softmax* (`calcular_pesos_atencao`)**
   - Aplica `torch.softmax(pontuacoes_escaladas, dim=-1)`, convertendo cada linha da grade `(6, 6)` em pesos positivos que somam `1`.

7. **Cálculo dos vetores de contexto (`calcular_vetores_contexto`)**
   - Executa `pesos @ valores` (`(6, 6) @ (6, 2) -> (6, 2)`), combinando os vetores de valor na proporção dos pesos de atenção para produzir um vetor de contexto por token.

8. **Exibição e orquestração (`exibir_resultados`, `executar`)**
   - Imprime as pontuações escaladas `(6, 6)` e os vetores de contexto `(6, 2)`, retornando `(entradas, consultas, chaves, valores, pontuacoes, pontuacoes_escaladas, pesos, vetores_contexto)` para eventual reutilização ou inspeção interativa.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`torch`** (PyTorch) instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo25`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo25.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo25.py
```

### Saída esperada

```text
pontuações escaladas:
 tensor([[0.6528, 0.9578, 0.9363, 0.5593, 0.2851, 0.8011],
        [0.8984, 1.3098, 1.2806, 0.7633, 0.3944, 1.0918],
        [0.8870, 1.2929, 1.2641, 0.7534, 0.3895, 1.0775],
        [0.4930, 0.7189, 0.7029, 0.4190, 0.2164, 0.5993],
        [0.4323, 0.6236, 0.6099, 0.3621, 0.1914, 0.5167],
        [0.6361, 0.9309, 0.9101, 0.5432, 0.2784, 0.7776]])

vetores de contexto (um por token):
 tensor([[0.2996, 0.8053],
        [0.3061, 0.8210],
        [0.3058, 0.8203],
        [0.2948, 0.7939],
        [0.2927, 0.7891],
        [0.2990, 0.8040]])
```

> **O que observar na saída:**
> - **A matriz de pontuações não é mais simétrica:** diferentemente de `entradas @ entradas.T` no **Passo 23**, agora comparamos `consultas` com `chaves` (projeções distintas). Repare que `score(the -> mad) = 0.9578`, enquanto `score(mad -> the) = 0.8984`. Essa assimetria é essencial na linguagem natural: um pronome precisa buscar seu substantivo, mas o contrário não tem o mesmo papel.
> - **Efeito do escalonamento por `√d_k`:** com `d_k = 2`, cada produto escalar bruto foi dividido por `√2 ≈ 1.4142`, reduzindo picos como `1.8523` (`mad -> mad`) para `1.3098` e mantendo o *softmax* bem comportado. Em arquiteturas reais como o GPT-2 (`d_k = 64`, `√64 = 8`), essa divisão é indispensável para evitar gradientes próximos de zero.
> - **Nova dimensão de saída (`(6, 2)`) e pesos ainda aleatórios:** cada token agora gera um vetor de contexto 2D (`d_out = 2`), desacoplado de `d_in = 3` — por exemplo, `"mad"` (linha `1`) resulta em `[0.3061, 0.8210]`. Como `W_query`, `W_key` e `W_value` foram inicializadas com números aleatórios positivos (`torch.rand`), os seis vetores de contexto ainda ficam próximos entre si; durante o treinamento, o gradiente moldará essas matrizes para destacar relações reais.
>
> **Por que isso importa:** esta é a equação central dos Transformers modernos — $\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$. Tudo o que um LLM aprende sobre concordância, correferência e dependência de longo alcance vive nas matrizes `W_query`, `W_key` e `W_value`. Nos próximos passos, vamos encapsular exatamente esta lógica em um módulo PyTorch reutilizável (`nn.Module` com camadas `nn.Linear`) e introduzir a **máscara causal** para impedir que tokens espiem o futuro.

---

## Estrutura de funções

| Função | Responsabilidade |
| --- | --- |
| `criar_embeddings_exemplo(valores)` | Converte a lista de coordenadas manuais em um tensor `torch.float32` com formato `(6, 3)`. |
| `criar_pesos_qkv(dimensao_entrada, dimensao_saida, semente)` | Fixa `torch.manual_seed(semente)` e cria os parâmetros `w_query`, `w_key` e `w_value` com formato `(d_in, d_out)`. |
| `projetar_qkv(entradas, w_query, w_key, w_value)` | Projeta `entradas` nos espaços de `consultas` (`Q`), `chaves` (`K`) e `valores` (`V`), cada um com formato `(6, 2)`. |
| `calcular_pontuacoes_atencao(consultas, chaves)` | Calcula a matriz `(6, 6)` de pontuações brutas entre cada consulta e cada chave com `consultas @ chaves.T`. |
| `escalar_pontuacoes(pontuacoes, chaves)` | Divide a matriz de pontuações por `raiz(d_k)` (`chaves.shape[-1] ** 0.5`) para manter a estabilidade numérica do *softmax*. |
| `calcular_pesos_atencao(pontuacoes_escaladas, dim)` | Aplica `torch.softmax(pontuacoes_escaladas, dim=dim)` (padrão `dim=-1`) para normalizar cada linha em pesos positivos que somam `1`. |
| `calcular_vetores_contexto(pesos, valores)` | Calcula `pesos @ valores` (`(6, 6) @ (6, 2) -> (6, 2)`), retornando o vetor de contexto de cada token da frase. |
| `exibir_resultados(pontuacoes_escaladas, vetores_contexto)` | Imprime no terminal a matriz de pontuações escaladas e os vetores de contexto produzidos. |
| `executar()` | Orquestra criação dos *embeddings*, inicialização e projeção `Q/K/V`, cálculo e escalonamento das pontuações, *softmax*, vetores de contexto e exibição dos resultados, retornando `(entradas, consultas, chaves, valores, pontuacoes, pontuacoes_escaladas, pesos, vetores_contexto)`. |
