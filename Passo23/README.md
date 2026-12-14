# Passo 23 — Autoatenção Completa para Todos os Tokens de Uma Vez

No **Passo 22**, fechamos o ciclo da autoatenção simples (**pontuação → *softmax* → soma ponderada**) para um único token de consulta (`"mad"`, `x^2`). Neste passo, generalizamos exatamente a mesma conta para **todos os seis tokens da frase *"the mad hatter poured more tea"* simultaneamente**, trocando laços `for` por três operações vetorizadas de multiplicação de matrizes e *softmax*.

A ideia central combina três conceitos:

- **Todas as pontuações em uma única multiplicação (`entradas @ entradas.T`):** multiplicar a matriz `(6, 3)` pela sua transposta `(3, 6)` calcula todos os `36` produtos escalares entre cada par de tokens de uma só vez, produzindo a grade `(6, 6)` de pontuações de atenção (`pontuacoes[i, j] = x^i · x^j`).
- **Normalização por linha (`torch.softmax(..., dim=-1)`):** o argumento `dim=-1` aplica o *softmax* ao longo do último eixo (as colunas de cada linha). Assim, cada linha `i` da matriz `(6, 6)` se transforma em uma distribuição de probabilidades que soma exatamente `1.0000` e responde *"quanto o token `i` presta atenção em cada token da frase?"*.
- **Todos os vetores de contexto de uma vez (`pesos @ entradas`):** multiplicar a matriz de pesos `(6, 6)` pela matriz de *embeddings* `(6, 3)` produz a matriz `(6, 3)` `vetores_contexto`, em que cada linha `i` é o vetor de contexto `z^i` do token `i` — sem nenhum laço em Python.

---

## O que o script faz

O arquivo [`passo23.py`](./passo23.py) reaproveita os *embeddings* manuais do **Passo 19** e executa o ciclo completo da autoatenção vetorizada para todos os seis tokens, em seis etapas principais:

1. **Construção dos *embeddings* de exemplo (`criar_embeddings_exemplo`)**
   - Monta o tensor `entradas` (`torch.float32`, formato `(6, 3)`) com os seis vetores 3D correspondentes a `["the", "mad", "hatter", "poured", "more", "tea"]`.

2. **Cálculo da matriz de pontuações brutas (`calcular_pontuacoes_atencao`)**
   - Executa `entradas @ entradas.T` (`(6, 3) @ (3, 6) -> (6, 6)`), comparando todos os tokens entre si via produto escalar em uma única operação matricial.

3. **Normalização linha a linha via *softmax* (`calcular_pesos_atencao`)**
   - Aplica `torch.softmax(pontuacoes, dim=-1)`, convertendo cada linha da grade `(6, 6)` em pesos positivos que somam `1`.

4. **Cálculo de todos os vetores de contexto (`calcular_vetores_contexto`)**
   - Executa `pesos @ entradas` (`(6, 6) @ (6, 3) -> (6, 3)`), obtendo em uma só multiplicação um vetor de contexto `z^i` para cada um dos seis tokens.

5. **Exibição da matriz de pesos (`exibir_matriz_pesos_atencao`)**
   - Imprime a grade `(6, 6)` de pesos de atenção em formato tabular com colunas alinhadas (`3` casas decimais) e exibe `pesos.sum(dim=-1)` para confirmar que todas as seis linhas somam `1.0000`.

6. **Orquestração (`executar`)**
   - Encadeia criação dos *embeddings*, cálculo das pontuações, normalização com *softmax*, cálculo dos vetores de contexto e exibição da tabela, retornando `(entradas, pontuacoes, pesos, vetores_contexto)` para eventual reutilização ou inspeção interativa.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`torch`** (PyTorch) instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo23`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo23.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo23.py
```

### Saída esperada

```text
matriz de pesos de atenção:

               the      mad   hatter   poured     more      tea
the          0.210    0.201    0.198    0.124    0.122    0.145
mad          0.139    0.238    0.233    0.124    0.108    0.158
hatter       0.139    0.237    0.233    0.124    0.111    0.156
poured       0.144    0.207    0.205    0.146    0.126    0.172
more         0.153    0.196    0.197    0.137    0.188    0.130
tea          0.138    0.218    0.213    0.142    0.099    0.190

Linha i = 'quanto o token i presta atenção em cada token?'
Cada linha soma 1: tensor([1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000])
```

> **O que observar na saída:**
> - **Consistência exata com os Passos 21 e 22:** repare na segunda linha (`mad`): `[0.139, 0.238, 0.233, 0.124, 0.108, 0.158]` são exatamente os mesmos pesos do **Passo 21** (exibidos aqui com `3` casas decimais), e a segunda linha de `vetores_contexto` reproduz o mesmo vetor `[0.4419, 0.6515, 0.5683]` do **Passo 22** — agora calculado em paralelo com os outros cinco tokens.
> - **Matriz de pontuações simétrica, matriz de pesos assimétrica:** embora `entradas @ entradas.T` seja simétrica (`x^i · x^j == x^j · x^i`), o *softmax* normaliza cada linha pelo seu próprio denominador; por isso `peso(the -> mad) = 0.201`, enquanto `peso(mad -> the) = 0.139`.
> - **Cada linha é uma distribuição de probabilidades completa:** `pesos.sum(dim=-1)` retorna `tensor([1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000])`, confirmando que `dim=-1` normalizou ao longo das colunas de cada linha, e não das colunas inteiras da matriz.
>
> **Por que isso importa:** com apenas três linhas de álgebra linear (`entradas @ entradas.T`, `softmax(..., dim=-1)` e `pesos @ entradas`), toda a sequência é processada em paralelo — exatamente o motivo pelo qual GPUs executam Transformers em altíssima velocidade. Porém, até aqui a atenção ainda não possui **parâmetros treináveis**: o modelo não consegue *aprender* quem deve prestar atenção em quem. Nos próximos passos, introduziremos as projeções aprendíveis **Query (`W_q`)**, **Key (`W_k`)** e **Value (`W_v`)**, transformando esta autoatenção simples na autoatenção treinável usada em LLMs reais.

---

## Estrutura de funções

| Função | Responsabilidade |
| --- | --- |
| `criar_embeddings_exemplo(valores)` | Converte a lista de coordenadas manuais em um tensor `torch.float32` com formato `(6, 3)`. |
| `calcular_pontuacoes_atencao(entradas)` | Calcula a matriz `(6, 6)` de pontuações de atenção entre todos os pares de tokens com `entradas @ entradas.T`. |
| `calcular_pesos_atencao(pontuacoes, dim)` | Aplica `torch.softmax(pontuacoes, dim=dim)` (padrão `dim=-1`) para normalizar cada linha em pesos positivos que somam `1`. |
| `calcular_vetores_contexto(pesos, entradas)` | Calcula `pesos @ entradas` (`(6, 6) @ (6, 3) -> (6, 3)`), retornando o vetor de contexto de cada token da frase. |
| `exibir_matriz_pesos_atencao(pesos, palavras, largura_coluna)` | Imprime a matriz de pesos de atenção em tabela alinhada e exibe a soma de cada linha (`pesos.sum(dim=-1)`). |
| `executar()` | Orquestra a criação dos *embeddings*, o cálculo das pontuações, a normalização via *softmax*, o cálculo dos vetores de contexto, a exibição da matriz e retorna `(entradas, pontuacoes, pesos, vetores_contexto)`. |
