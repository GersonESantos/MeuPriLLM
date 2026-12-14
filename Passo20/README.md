# Passo 20 — Pontuações de Atenção com Produto Escalar (Um Token de Consulta)

No **Passo 19**, definimos seis pequenos *embeddings* manuais (`6 × 3`) para a frase *"the mad hatter poured more tea"* para enxergar cada número da matemática da autoatenção. Neste passo, damos o primeiro passo operacional do mecanismo de **autoatenção** (*self-attention*): escolhemos um token de consulta (*query*) — `"mad"` (`x^2`) — e calculamos uma **pontuação de atenção** (*attention score*) para cada token da frase usando o **produto escalar** (`torch.dot`).

A ideia central combina três conceitos:

- **Um token de consulta (*query*):** selecionamos `consulta = entradas[1]` (`"mad"`, vetor `[0.55, 0.87, 0.66]`, formato `(3,)`) e perguntamos *"o quanto cada palavra da frase é semelhante ou relevante para `"mad"`?"*.
- **Produto escalar como medida de alinhamento:** o produto escalar entre dois vetores `a` e `b` é simplesmente a soma das multiplicações coordenada a coordenada — `torch.dot(a, b) = a[0]*b[0] + a[1]*b[1] + a[2]*b[2]`. Vetores que apontam em direções parecidas produzem valores maiores; vetores desalinhados produzem valores menores.
- **Pontuações brutas (*attention scores*) antes da normalização:** o vetor `pontuacoes` (formato `(6,)`) guarda os seis números crus de similaridade entre `"mad"` e cada token da sequência. Esses valores ainda não somam `1` — nos próximos passos, serão normalizados em **pesos de atenção** (*attention weights*) via *softmax* para ponderar a combinação final dos vetores.

---

## O que o script faz

O arquivo [`passo20.py`](./passo20.py) reaproveita os seis *embeddings* manuais do **Passo 19** e calcula as pontuações de atenção de `"mad"` em relação a todos os tokens da frase, em quatro etapas principais:

1. **Construção dos *embeddings* de exemplo (`criar_embeddings_exemplo`)**
   - Monta o tensor `entradas` (`torch.float32`, formato `(6, 3)`) com os seis vetores 3D correspondentes a `["the", "mad", "hatter", "poured", "more", "tea"]`.

2. **Cálculo das pontuações de atenção (`calcular_pontuacoes_atencao`)**
   - Extrai o vetor de consulta `consulta = entradas[1]` (`"mad"`, formato `(3,)`).
   - Aloca `pontuacoes = torch.empty(entradas.shape[0])` (`6` posições) e preenche cada posição `i` com `torch.dot(consulta, x_i)`.

3. **Conferência manual do produto escalar (`produto_escalar_manual`)**
   - Recalcula explicitamente `sum(a_i * b_i)` sobre as `3` dimensões entre `"mad"` (`entradas[1]`) e `"the"` (`entradas[0]`), provando que `torch.dot` não faz nada além dessa soma de produtos.

4. **Exibição dos resultados (`exibir_pontuacoes`, `executar`)**
   - Imprime `score(mad, <token>)` com `4` casas decimais para os `6` tokens e exibe lado a lado a conferência manual e o valor retornado por `torch.dot`.
   - Retorna `(entradas, consulta, pontuacoes)` para eventual reutilização ou inspeção interativa.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`torch`** (PyTorch) instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo20`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo20.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo20.py
```

### Saída esperada

```text
  score(mad, the    ) = 0.9544
  score(mad, mad    ) = 1.4950
  score(mad, hatter ) = 1.4754
  score(mad, poured ) = 0.8434
  score(mad, more   ) = 0.7070
  score(mad, tea    ) = 1.0865

(O produto escalar de dois vetores a, b é simplesmente sum(a_i * b_i).)
Conferência manual: 0.9544000625610352 vs 0.9544000625610352
```

> **O que observar na saída:**
> - **Autoalinhamento e vizinho mais próximo no topo:** `"mad"` consigo mesmo tem a maior pontuação (`1.4950`), seguido muito de perto por `"hatter"` (`1.4754`) — reflexo direto das coordenadas quase idênticas que observamos no **Passo 19** (`[0.55, 0.87, 0.66]` vs `[0.57, 0.85, 0.64]`).
> - **Menor alinhamento gera menor pontuação:** `"more"` (`[0.77, 0.25, 0.10]`), cujo vetor aponta em uma direção bem diferente, obtém a menor pontuação (`0.7070`).
> - **Precisão de ponto flutuante (`float32`):** a conferência manual resulta exatamente no mesmo valor `0.9544000625610352` que `torch.dot` (`0.55 × 0.43 + 0.87 × 0.15 + 0.66 × 0.89 = 0.9544`), mostrando a aritmética `float32` idêntica entre a soma explícita e a operação vetorizada do PyTorch.
>
> **Por que isso importa:** o produto escalar é o motor fundamental de comparação na autoatenção. A partir dessas pontuações brutas `attn_scores_2`, o próximo passo será normalizá-las em **pesos de atenção** (que somam `1`) e usá-las para combinar todos os tokens da frase no **vetor de contexto** de `"mad"`.

---

## Estrutura de funções

| Função | Responsabilidade |
| --- | --- |
| `criar_embeddings_exemplo(valores)` | Converte a lista de coordenadas manuais em um tensor `torch.float32` com formato `(6, 3)`. |
| `calcular_pontuacoes_atencao(entradas, indice_consulta)` | Seleciona o vetor de consulta (`indice_consulta`) e calcula o produto escalar (`torch.dot`) contra cada token de `entradas`. |
| `produto_escalar_manual(vetor_a, vetor_b)` | Calcula `sum(a_i * b_i)` elemento a elemento para conferir explicitamente o resultado de `torch.dot`. |
| `exibir_pontuacoes(pontuacoes, consulta, entradas, palavras, indice_consulta, indice_conferencia)` | Imprime todas as pontuações `score(consulta, token)` e exibe a comparação entre o cálculo manual e `torch.dot`. |
| `executar()` | Orquestra a criação dos *embeddings*, o cálculo das pontuações para `"mad"`, a exibição formatada e retorna `(entradas, consulta, pontuacoes)`. |

