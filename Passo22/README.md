# Passo 22 — Vetor de Contexto (Soma Ponderada dos Embeddings)

No **Passo 21**, normalizamos as seis pontuações brutas de `"mad"` (`x^2`) usando `torch.softmax(..., dim=0)` e obtivemos seis **pesos de atenção** (*attention weights*) positivos que somam exatamente `1.0000`. Neste passo, fechamos o ciclo completo da autoatenção simples combinando todos os vetores da frase *"the mad hatter poured more tea"* nessa exata proporção por meio de um produto vetor-matriz (`pesos @ entradas`), construindo o **vetor de contexto** (*context vector*, `z^2`) de `"mad"`.

A ideia central combina três conceitos:

- **Soma ponderada via produto vetor-matriz (`@`):** multiplicar um vetor de `6` pesos `(6,)` pela matriz de `6` *embeddings* `(6, 3)` produz um único vetor `(3,)` que corresponde exatamente a `0.1385·the + 0.2379·mad + 0.2333·hatter + 0.1240·poured + 0.1082·more + 0.1581·tea`. Em PyTorch, uma única operação `pesos @ entradas` substitui todo o laço de multiplicação e soma.
- **Um vetor reescrito à luz dos vizinhos (*context-aware*):** o *embedding* original de `"mad"` (`[0.5500, 0.8700, 0.6600]`) representa a palavra isolada. O vetor de contexto (`[0.4419, 0.6515, 0.5683]`) é uma mistura ponderada de toda a frase, dominada pelas palavras mais alinhadas com `"mad"` (`"mad"`, `"hatter"` e `"tea"`), mas ainda incorporando informação dos demais tokens.
- **A receita completa da atenção:** todo mecanismo de atenção segue sempre os mesmos três estágios — **pontuação** (medir alinhamento com produto escalar) → ***softmax*** (transformar em pesos que somam `1`) → **soma ponderada** (misturar os vetores de entrada segundo esses pesos).

---

## O que o script faz

O arquivo [`passo22.py`](./passo22.py) reaproveita os *embeddings* manuais do **Passo 19**, as pontuações de atenção do **Passo 20** e os pesos normalizados via *softmax* do **Passo 21**, acrescentando a combinação ponderada que produz o vetor de contexto de `"mad"`, em seis etapas principais:

1. **Construção dos *embeddings* de exemplo (`criar_embeddings_exemplo`)**
   - Monta o tensor `entradas` (`torch.float32`, formato `(6, 3)`) com os seis vetores 3D correspondentes a `["the", "mad", "hatter", "poured", "more", "tea"]`.

2. **Cálculo das pontuações brutas (`calcular_pontuacoes_atencao`)**
   - Seleciona o vetor de consulta `consulta = entradas[1]` (`"mad"`, formato `(3,)`) e calcula `torch.dot(consulta, x_i)` contra cada um dos `6` tokens, gerando o tensor 1-D `pontuacoes` (formato `(6,)`).

3. **Normalização via *softmax* (`calcular_pesos_atencao`)**
   - Aplica `torch.softmax(pontuacoes, dim=0)`, convertendo as seis pontuações brutas em seis pesos positivos cuja soma é `1`.

4. **Cálculo do vetor de contexto (`calcular_vetor_contexto`)**
   - Executa o produto vetor-matriz `pesos @ entradas` (`(6,) @ (6, 3) -> (3,)`), combinando os seis *embeddings* da frase na proporção dos pesos de atenção de `"mad"`.

5. **Exibição comparativa (`exibir_vetor_contexto`)**
   - Imprime lado a lado (em linhas alinhadas) o vetor original `entradas[1]` e o vetor com contexto `vetor_contexto`, encerrando com o resumo do fluxo completo da atenção.

6. **Orquestração (`executar`)**
   - Encadeia criação dos *embeddings*, cálculo das pontuações, normalização com *softmax*, soma ponderada e exibição dos resultados, retornando `(entradas, consulta, pontuacoes, pesos, vetor_contexto)` para eventual reutilização ou inspeção interativa.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`torch`** (PyTorch) instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo22`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo22.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo22.py
```

### Saída esperada

```text
'mad' original:         tensor([0.5500, 0.8700, 0.6600])
'mad' com contexto:     tensor([0.4419, 0.6515, 0.5683])

É isso. Isso é atenção: pontuação -> softmax -> soma ponderada.
```

> **O que observar na saída:**
> - **Mesma dimensão, novo significado enriquecido:** o vetor original `entradas[1]` e o vetor de contexto `vetor_contexto` têm exatamente o mesmo formato `(3,)`, mas cada coordenada foi atualizada pela média ponderada de toda a frase — por exemplo, na primeira dimensão: `0.1385×0.43 + 0.2379×0.55 + 0.2333×0.57 + 0.1240×0.22 + 0.1082×0.77 + 0.1581×0.05 ≈ 0.4419`.
> - **Influência proporcional dos vizinhos:** como `"mad"` (`23,8%`) e `"hatter"` (`23,3%`) concentram quase metade do peso total, o vetor resultante permanece próximo à região desses dois tokens, enquanto a contribuição de `"tea"` (`15,8%`), `"the"` (`13,9%`), `"poured"` (`12,4%`) e `"more"` (`10,8%`) puxa suavemente as coordenadas na direção do restante da frase.
> - **O operador `@` generaliza a soma ponderada:** em vez de escrever um laço `for` multiplicando cada peso `w_i` pelo vetor `x^i` e acumulando o resultado, `pesos @ entradas` realiza todas as multiplicações e somas em uma única operação vetorizada de álgebra linear.
>
> **Por que isso importa:** até aqui calculamos o vetor de contexto apenas para um token de consulta (`"mad"`). Como todas as três etapas se reduzem a produtos escalares, *softmax* e produto matriz-vetor, no próximo passo vamos generalizar exatamente essa mesma conta para **todos os seis tokens simultaneamente** usando multiplicação de matrizes (`entradas @ entradas.T`) — o motivo pelo qual GPUs executam Transformers em altíssima velocidade.

---

## Estrutura de funções

| Função | Responsabilidade |
| --- | --- |
| `criar_embeddings_exemplo(valores)` | Converte a lista de coordenadas manuais em um tensor `torch.float32` com formato `(6, 3)`. |
| `calcular_pontuacoes_atencao(entradas, indice_consulta)` | Seleciona o vetor de consulta (`indice_consulta`) e calcula o produto escalar (`torch.dot`) contra cada token de `entradas`. |
| `calcular_pesos_atencao(pontuacoes, dim)` | Aplica `torch.softmax(pontuacoes, dim=dim)` para normalizar as pontuações brutas em pesos de atenção positivos que somam `1`. |
| `calcular_vetor_contexto(pesos, entradas)` | Calcula a soma ponderada `pesos @ entradas` (`(6,) @ (6, 3) -> (3,)`), produzindo o vetor de contexto do token de consulta. |
| `exibir_vetor_contexto(entradas, vetor_contexto, palavras, indice_consulta)` | Imprime o vetor original e o vetor de contexto do token de consulta alinhados verticalmente, junto com o resumo do fluxo da atenção. |
| `executar()` | Orquestra a criação dos *embeddings*, o cálculo das pontuações, a normalização via *softmax*, o cálculo do vetor de contexto, a exibição formatada e retorna `(entradas, consulta, pontuacoes, pesos, vetor_contexto)`. |
