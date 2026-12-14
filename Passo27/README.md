# Passo 27 — Máscara Causal (Impedindo Tokens de Olhar para o Futuro)

No **Passo 26**, encapsulamos a autoatenção escalada na classe **`SelfAttention(nn.Module)`** com camadas **`nn.Linear`**. No entanto, nessa versão cada token enxerga a frase inteira — incluindo palavras que aparecem **depois** dele. Em um modelo de linguagem autoregressivo (como o GPT), cujo objetivo é prever o próximo token a partir apenas do que já foi visto, deixar um token consultar o futuro seria "colar na prova". Neste passo, construímos a **máscara causal (*causal mask*)** com `torch.triu(..., diagonal=1)`, preenchemos as pontuações futuras com `-inf` via `masked_fill()` e aplicamos o *softmax* escalado para obter uma matriz de atenção estritamente triangular inferior.

A ideia central combina três conceitos:

- **Máscara triangular superior com `torch.triu(..., diagonal=1)`:** criamos uma matriz `(6, 6)` de `1`s e aplicamos `torch.triu` (*upper triangle*) para manter `1` apenas **acima** da diagonal principal (posições futuras, onde coluna `j > i`) e `0` na diagonal e abaixo dela (presente e passado, `j <= i`). O parâmetro `diagonal=1` desloca o corte uma posição para cima para que cada token continue podendo olhar para si mesmo.
- **Bloqueio com `-inf` antes do *softmax* (`masked_fill`):** usando `pontuacoes.masked_fill(mascara.bool(), -torch.inf)`, estampamos $-\infty$ em todas as posições marcadas com `1`. Como na fórmula do *softmax* calculamos $e^{z}$ para cada pontuação e $e^{-\infty} = 0$, todas as posições futuras viram exatamente `0.0000` após o *softmax*.
- **Renormalização automática e sem vazamento de futuro:** aplicar `-inf` **antes** do *softmax* (em vez de zerar pesos depois e tentar renormalizar) faz o próprio *softmax* redistribuir `100%` do peso de atenção exclusivamente entre o token atual e os tokens anteriores, mantendo o cálculo totalmente diferenciável no grafo de *autograd*.

---

## O que o script faz

O arquivo [`passo27.py`](./passo27.py) reaproveita os *embeddings* manuais do **Passo 19** e o módulo `SelfAttention` do **Passo 26** para demonstrar, passo a passo, a construção e aplicação da máscara causal em sete etapas principais:

1. **Reaproveitamento de `SelfAttention` e dos *embeddings* (`criar_embeddings_exemplo`, `criar_modulo_atencao`)**
   - Monta o tensor `entradas` (`torch.float32`, formato `(6, 3)`) para `["the", "mad", "hatter", "poured", "more", "tea"]` e instancia `SelfAttention(d_in=3, d_out=2, qkv_bias=False)` com `torch.manual_seed(789)`, reproduzindo exatamente os mesmos pesos iniciais do **Passo 26**.

2. **Cálculo das pontuações brutas (`calcular_pontuacoes_atencao`)**
   - Projeta `consultas = sa.W_query(entradas)` e `chaves = sa.W_key(entradas)` (ambos `(6, 2)`) e calcula `pontuacoes = consultas @ chaves.T` (`(6, 6)`).

3. **Construção da máscara causal (`criar_mascara_causal`)**
   - Gera a matriz `(6, 6)` com `torch.triu(torch.ones(6, 6), diagonal=1)`, onde `1.` indica posições futuras a bloquear e `0.` indica posições permitidas.

4. **Aplicação de `-inf` nas posições futuras (`aplicar_mascara_causal`)**
   - Converte a máscara para booleana (`mascara.bool()`) e substitui as entradas `True` por `-torch.inf` via `pontuacoes.masked_fill(...)`.

5. **Cálculo dos pesos causais (`calcular_pesos_causais`)**
   - Divide as pontuações mascaradas por `√d_k` (`chaves.shape[-1] ** 0.5`) e aplica `torch.softmax(..., dim=-1)`, zerando o triângulo superior e garantindo que cada linha some `1`.

6. **Exibição dos três estágios (`exibir_resultados`)**
   - Imprime no terminal a máscara triangular `(6, 6)`, a matriz de pontuações com `-inf` acima da diagonal e os pesos de atenção causais após o *softmax*.

7. **Orquestração e retorno (`executar`)**
   - Conecta todas as etapas e retorna `(entradas, sa, pontuacoes, mascara, pontuacoes_mascaradas, pesos_causais)` para eventual reutilização ou inspeção interativa.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`torch`** (PyTorch) instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo27`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo27.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo27.py
```

### Saída esperada

```text
a máscara (1 = bloquear):
 tensor([[0., 1., 1., 1., 1., 1.],
        [0., 0., 1., 1., 1., 1.],
        [0., 0., 0., 1., 1., 1.],
        [0., 0., 0., 0., 1., 1.],
        [0., 0., 0., 0., 0., 1.],
        [0., 0., 0., 0., 0., 0.]])

pontuações com o futuro definido como -inf:
 tensor([[0.2899,   -inf,   -inf,   -inf,   -inf,   -inf],
        [0.4656, 0.1723,   -inf,   -inf,   -inf,   -inf],
        [0.4594, 0.1703, 0.1731,   -inf,   -inf,   -inf],
        [0.2642, 0.1024, 0.1036, 0.0186,   -inf,   -inf],
        [0.2183, 0.0874, 0.0882, 0.0177, 0.0786,   -inf],
        [0.3408, 0.1270, 0.1290, 0.0198, 0.1290, 0.0078]],
       grad_fn=<MaskedFillBackward0>)

após o softmax (observe o triângulo inferior limpo):
 tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.5517, 0.4483, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.3800, 0.3097, 0.3103, 0.0000, 0.0000, 0.0000],
        [0.2758, 0.2460, 0.2462, 0.2319, 0.0000, 0.0000],
        [0.2175, 0.1983, 0.1984, 0.1888, 0.1971, 0.0000],
        [0.1935, 0.1663, 0.1666, 0.1542, 0.1666, 0.1529]],
       grad_fn=<SoftmaxBackward0>)
```

> **O que observar na saída:**
> - **Triângulo superior exatamente zerado e linhas somando `1`:** na linha `0` (`"the"`), apenas o próprio token está disponível, então ele recebe `1.0000` e todos os cinco tokens futuros ficam com `0.0000`. Na linha `1` (`"mad"`), o peso se divide entre `"the"` (`0.5517`) e `"mad"` (`0.4483`), somando `1.0000`. Na linha `5` (`"tea"`), por ser o último token da frase, todas as seis posições são visíveis (`0.1935 + 0.1663 + 0.1666 + 0.1542 + 0.1666 + 0.1529 ≈ 1.0000`).
> - **Por que `diagonal=1` é obrigatório:** se usássemos `diagonal=0`, a diagonal principal também receberia `1` e seria preenchida com `-inf`. A primeira linha ficaria inteira com `-inf`, produzindo `NaN` (*Not a Number*) ao calcular o *softmax*.
> - **Grafo de *autograd* preservado (`grad_fn=<MaskedFillBackward0>` e `grad_fn=<SoftmaxBackward0>`):** tanto `masked_fill` quanto `softmax` são operações diferenciáveis ligadas às camadas `nn.Linear` de `SelfAttention`; durante o backpropagation, o gradiente flui apenas pelas posições visíveis do passado e do presente.
>
> **Por que isso importa:** a máscara causal é o truque que permite treinar um GPT sobre todos os tokens de uma sequência **em paralelo** numa única multiplicação de matrizes, sem que nenhum token veja a resposta do próximo. Nos próximos passos, vamos visualizar essa atenção causal em um mapa de calor, adicionar ***dropout*** e empacotar tudo em um módulo `CausalAttention` com suporte a ***batches*** e **múltiplas cabeças**.

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `SelfAttention` | Subclasse de `torch.nn.Module` (do Passo 26) que fornece as camadas treináveis `W_query`, `W_key` e `W_value`. |
| `criar_embeddings_exemplo(valores)` | Converte a lista de coordenadas manuais em um tensor `torch.float32` com formato `(6, 3)`. |
| `criar_modulo_atencao(dimensao_entrada, dimensao_saida, qkv_bias, semente)` | Fixa `torch.manual_seed(semente)` e instancia `SelfAttention` com inicialização reproduzível. |
| `calcular_pontuacoes_atencao(sa, entradas)` | Projeta `consultas` (`Q`) e `chaves` (`K`) com `sa.W_query` e `sa.W_key` e calcula a matriz `(6, 6)` de pontuações `Q @ K^T`. |
| `criar_mascara_causal(tamanho_contexto, diagonal)` | Constrói a matriz triangular superior `(6, 6)` com `torch.triu(torch.ones(...), diagonal=diagonal)` (`1` = futuro bloqueado). |
| `aplicar_mascara_causal(pontuacoes, mascara)` | Substitui por `-torch.inf` todas as pontuações em que `mascara.bool()` é `True`. |
| `calcular_pesos_causais(pontuacoes_mascaradas, chaves, dim)` | Divide as pontuações mascaradas por `raiz(d_k)` e aplica `torch.softmax(..., dim=dim)` para zerar o futuro e normalizar cada linha. |
| `exibir_resultados(mascara, pontuacoes_mascaradas, pesos_causais)` | Imprime a máscara causal, as pontuações mascaradas com `-inf` e os pesos finais pós-*softmax*. |
| `executar()` | Orquestra todo o fluxo do Passo 27, exibe os resultados e retorna `(entradas, sa, pontuacoes, mascara, pontuacoes_mascaradas, pesos_causais)`. |
