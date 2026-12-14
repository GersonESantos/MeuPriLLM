# Passo 42 — Perda de Entropia Cruzada (*Cross-Entropy*), Perplexidade e Limpeza de Memória

No **Passo 41**, passamos duas sequências de `3` tokens (`"Alice fell down"` e `"The Mad H"`) com seus alvos deslocados em `+1` pelo **`GPTModel(GPT_CONFIG_124M)`** ainda não treinado e extraímos as `6` probabilidades atribuídas aos tokens corretos seguintes — todas na casa de `~10⁻⁵`. Agora precisamos condensar essas `6` probabilidades em **um único número escalar diferenciável** que diga ao otimizador o quão mal o modelo está indo: a **perda de entropia cruzada (*cross-entropy loss*)**. Neste passo, calculamos essa perda **à mão** (`-torch.log(p).mean()`), verificamos que **`torch.nn.functional.cross_entropy`** sobre os *logits* achatados produz exatamente o mesmo número (`11.5116548538208`), convertemos a perda em **perplexidade** ($e^{\text{loss}} \approx 99.873$) para torná-la legível por humanos e, por fim, liberamos da memória os `~650 MB` do modelo de demonstração de `163M` de parâmetros com `free()`.

A ideia central combina quatro conceitos:

- **Entropia cruzada passo a passo (*negative log-likelihood*):** trabalhar diretamente com produtos de probabilidades muito pequenas ($p_1 \cdot p_2 \cdots p_6 \approx 10^{-30}$) causa *underflow* numérico em ponto flutuante. Aplicar o logaritmo natural transforma produtos em somas bem comportadas ($\log p_i < 0$ para $p_i \in (0, 1)$), negar o resultado torna a penalidade positiva (quanto menor $p_i$, maior $-\log p_i$; quando $p_i \to 1$, $-\log p_i \to 0$) e tirar a média produz a perda média por token:
  $$\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \log p_i$$
- **Equivalência com `torch.nn.functional.cross_entropy`:** em uma única chamada otimizada e numericamente estável (*log-sum-exp* fundido, sem risco de perder precisão ao calcular `softmax` e `log` separados), o PyTorch faz exatamente `softmax` $\rightarrow$ seleção do token-alvo $\rightarrow$ `log` $\rightarrow$ negação $\rightarrow$ média. Como `F.cross_entropy` espera *logits* 2-D `(exemplos, vocab_size)` e alvos 1-D `(exemplos,)`, achatamos os dois primeiros eixos com `logits.flatten(0, 1)` (`(2, 3, 50257) -> (6, 50257)`) e `alvos.flatten()` (`(2, 3) -> (6,)`).
- **Perplexidade ($e^{\text{loss}}$):** um valor de perda como `11,51` é abstrato fora de contexto. Elevar `e` à perda ($\text{perplexidade} = e^{\mathcal{L}}$) traduz a perda para o **número efetivo de opções** entre as quais o modelo está hesitando como se escolhesse uniformemente ao acaso. Um chute perfeitamente uniforme sobre o vocabulário do GPT-2 teria $\mathcal{L} = \ln(50.257) \approx 10,825$ e perplexidade `50.257`; um modelo bem treinado cai para algo em torno de `20`.
- **Reaproveitamento consciente de memória (`del` + `free()`):** o modelo não treinado de `163.009.536` parâmetros já cumpriu seu papel didático nos **Passos 38–42**. Remover as referências a `modelo`, `logits` e `probas` e chamar `free()` (**Passo 02** — `gc.collect()` mais limpeza de cache CUDA/MPS quando aplicável) devolve os `~650 MB` ao sistema antes de iniciarmos a etapa de treinamento real.

---

## O que o script faz

O arquivo [`passo42.py`](./passo42.py) mantém a execução completamente autocontida (reaproveitando `pick_device`, `free`, `GPT_CONFIG_124M`, `MultiHeadAttention`, `LayerNorm`, `GELU`, `FeedForward`, `TransformerBlock`, `GPTModel` e o lote de entradas/alvos dos passos anteriores), calcula e compara as duas formulações da perda, converte em perplexidade e libera o modelo de demonstração, organizado em seis etapas principais:

1. **Configuração, constantes e utilitários de memória (`GPT_CONFIG_124M`, `SEMENTE`, `IDS_ENTRADAS`, `IDS_ALVOS`, `pick_device`, `free`)**
   - Reaproveita `GPT_CONFIG_124M` (**Passo 31**), a mesma semente (`SEMENTE = 123`) e as mesmas duas sequências de `3` tokens com alvos deslocados em `+1` do **Passo 41**, além das funções `pick_device()` e `free()` introduzidas no **Passo 02**.

2. **Componentes reutilizados (`MultiHeadAttention`, `LayerNorm`, `GELU`, `FeedForward`, `TransformerBlock`, `GPTModel`)**
   - Mantém no próprio arquivo as implementações exatas dos **Passos 30, 33, 34, 35, 37 e 38**, garantindo execução independente sem importações cruzadas entre pastas.

3. **Passagem direta e probabilidades dos tokens-alvo (`criar_modelo_gpt`, `criar_lote_entradas_alvos`, `calcular_probabilidades`, `extrair_probabilidades_alvo`)**
   - Instancia `GPTModel(GPT_CONFIG_124M)` em `modelo.eval()`, executa `modelo(entradas)` dentro de `with torch.no_grad():` para obter `logits` `(2, 3, 50257)` e `probas` `(2, 3, 50257)`, e extrai `probas_alvo_1` e `probas_alvo_2` (cada um com `3` probabilidades).

4. **Cálculo da perda à mão vs. `cross_entropy` e perplexidade (`calcular_perda_manual`, `calcular_perda_cross_entropy`, `calcular_perplexidade`)**
   - `calcular_perda_manual` concatena `probas_alvo_1` e `probas_alvo_2` em um vetor de `6` números (`torch.cat`), aplica `torch.log`, nega e calcula a média (`.mean()`).
   - `calcular_perda_cross_entropy` achata `logits` para `(6, 50257)` com `logits.flatten(0, 1)` e `alvos` para `(6,)` com `alvos.flatten()`, chamando `F.cross_entropy(...)`.
   - `calcular_perplexidade` calcula `torch.exp(perda)`.

5. **Exibição dos resultados e liberação do modelo (`exibir_resultados`, `liberar_modelo_demo`)**
   - Imprime as duas perdas lado a lado para provar que concordam, exibe a perplexidade formatada e a explicação intuitiva comparando com o tamanho do vocabulário (`50.257`), remove as referências ao modelo/tensores grandes e executa `liberar_modelo_demo()` (`free()`).

6. **Orquestração (`executar`)**
   - Reproduz integralmente a célula do notebook original, executa `del modelo, logits, probas` antes de chamar `liberar_modelo_demo()` para efetivamente liberar a memória e retorna `(config, entradas, alvos, probas_alvo_1, probas_alvo_2, perda_manual, perda_torch, perplexidade)`.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`torch`** (PyTorch) instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo42`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo42.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo42.py
```

### Saída esperada

```text
perda, calculada à mão: 11.5116548538208
perda, via cross_entropy: 11.5116548538208

perplexidade: 99,873

PERPLEXIDADE é a perda em formato legível: 'o modelo está tão confuso como se
estivesse escolhendo uniformemente ao acaso entre essa quantidade de opções.'

Um chute puramente aleatório seria 50,257 (o vocabulário inteiro). Estamos PIOR
do que isso, porque o modelo não é uniforme — ele erra com confiança.
Um modelo bem treinado chega perto de 20.

💾 modelo de demonstração de 163M não treinado liberado da memória
```

> **O que observar na saída:**
> - **Concordância exata entre o cálculo manual e o `F.cross_entropy` (`11.5116548538208`):** ambas as linhas exibem exatamente o mesmo valor até a última casa decimal impressa. Isso comprova na prática que `torch.nn.functional.cross_entropy(logits.flatten(0, 1), alvos.flatten())` não é uma "caixa-preta mágica": ela executa exatamente `softmax` $\rightarrow$ seleção dos tokens-alvo $\rightarrow$ `log` $\rightarrow$ negação $\rightarrow$ média, porém de forma fundida e numericamente mais estável para o treinamento.
> - **Conferência passo a passo a partir das `6` probabilidades do Passo 41:**
>   - Sequência 1: `p ≈ [1.0332e-05, 9.5400e-06, 9.7464e-06]` $\Rightarrow$ `-\log p ≈ [11.4803, 11.5600, 11.5386]`;
>   - Sequência 2: `p ≈ [2.1067e-05, 7.2945e-06, 6.8255e-06]` $\Rightarrow$ `-\log p ≈ [10.7678, 11.8284, 11.8948]`;
>   - Média das `6` penalidades: `(11.4803 + 11.5600 + 11.5386 + 10.7678 + 11.8284 + 11.8948) / 6 ≈ 11.511655`.
> - **Por que `logits.flatten(0, 1)` e `alvos.flatten()` são necessários:** nossos *logits* têm 3 dimensões `(lote=2, tokens=3, vocab=50257)` e nossos alvos têm 2 dimensões `(lote=2, tokens=3)`. Como cada uma das `2 × 3 = 6` posições é um problema independente de classificação sobre `50.257` classes, `flatten(0, 1)` junta apenas os eixos `0` e `1` em `(6, 50257)`, enquanto `alvos.flatten()` achata os alvos em `(6,)`.
> - **Por que a perplexidade (`99.873`) é PIOR do que chutar ao acaso (`50.257`):** um modelo que atribuísse probabilidade uniforme `1 / 50.257` a cada token teria perda $\ln(50.257) \approx 10,825$ e perplexidade `50.257`. Nosso modelo recém-inicializado possui pesos aleatórios que geram *logits* desiguais, fazendo com que a `softmax` concentre probabilidade em tokens errados e empurre a média geométrica das probabilidades dos tokens corretos para `1 / 99.873 ≈ 1,00e-05` — cerca de metade do chute uniforme. Em outras palavras, ele está **errando com confiança**.
> - **Por que liberar o modelo de `163M` agora:** manter um `GPTModel` de `621,8 MB` (em `float32`) sem uso ocupa RAM/VRAM preciosa para os próximos passos. Ao remover as referências (`del modelo, logits, probas`) e acionar `free()`, o coletor de lixo do Python e o alocador da GPU devolvem imediatamente essa memória.
>
> **Por que isso importa:** a função `F.cross_entropy(logits.flatten(0, 1), targets.flatten())` é o **coração matemático do treinamento de praticamente todo LLM moderno**. Agora que sabemos construir o modelo, gerar texto e medir seu erro com um único escalar diferenciável (e acompanhá-lo intuitivamente via perplexidade), temos todas as peças prontas para entrar no **laço de treinamento** e fazer a perda despencar de `~11,5` até o modelo realmente aprender a escrever no estilo de *Alice no País das Maravilhas*.

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `pick_device()` | Seleciona automaticamente o melhor dispositivo disponível (`cuda`, `mps` no PyTorch $\ge 2.9$, ou `cpu`), reaproveitado do Passo 02. |
| `free(dispositivo)` | Executa `gc.collect()` e limpa o cache da GPU (`torch.cuda.empty_cache` ou `torch.mps.empty_cache`) para devolver memória ao sistema (Passo 02). |
| `MultiHeadAttention` | Subclasse de `torch.nn.Module` (Passo 30) que executa autoatenção causal multicabeças com projeções `Q`/`K`/`V`, máscara triangular em `register_buffer`, *dropout* e `out_proj`. |
| `LayerNorm` | Subclasse de `torch.nn.Module` (Passo 33) que normaliza o último eixo para média `~0` e variância `~1` (`unbiased=False`) com parâmetros treináveis `scale` e `shift`. |
| `GELU` | Subclasse de `torch.nn.Module` (Passo 34) que aplica a aproximação via `tanh` da função de ativação GELU elemento a elemento. |
| `FeedForward` | Subclasse de `torch.nn.Module` (Passo 35) que expande cada token `4×` (`768 -> 3072`), aplica `GELU` e contrai de volta a `768`. |
| `TransformerBlock` | Subclasse de `torch.nn.Module` (Passo 37) que combina atenção multicabeças, rede *Feed-Forward*, duas `LayerNorm` (Pre-LN), *dropout* e duas conexões residuais em um bloco do GPT-2. |
| `GPTModel` | Subclasse de `torch.nn.Module` (Passo 38) que implementa a arquitetura completa do GPT-2 (embeddings de token e de posição, *dropout*, pilha de `12` `TransformerBlock`, `LayerNorm` final e cabeça linear de saída). |
| `criar_modelo_gpt(cfg, semente)` | Instancia `GPTModel` a partir de `cfg`, com suporte opcional a `torch.manual_seed(semente)`. |
| `criar_lote_entradas_alvos(ids_entradas, ids_alvos)` | Converte as listas de IDs das duas entradas de `3` tokens e de seus alvos deslocados em `+1` nos tensores inteiros `(2, 3)`. |
| `calcular_probabilidades(modelo, entradas)` | Executa `modelo(entradas)` dentro de `torch.no_grad()` e aplica `torch.softmax(logits, dim=-1)`, devolvendo `(logits, probas)` no formato `(2, 3, 50257)`. |
| `extrair_probabilidades_alvo(probas, alvos)` | Usa indexação avançada (`probas[i, [0, 1, 2], alvos[i]]`) para extrair as `3` probabilidades atribuídas aos tokens corretos em cada sequência. |
| `calcular_perda_manual(probas_alvo_1, probas_alvo_2)` | Concatena as `6` probabilidades-alvo com `torch.cat`, aplica `torch.log`, nega e calcula a média (`-log_probas.mean()`). |
| `calcular_perda_cross_entropy(logits, alvos)` | Achata `logits` para `(6, 50257)` e `alvos` para `(6,)` e calcula a mesma perda em uma chamada via `torch.nn.functional.cross_entropy`. |
| `calcular_perplexidade(perda)` | Converte a perda escalar em perplexidade aplicando `torch.exp(perda)`. |
| `liberar_modelo_demo(nomes, dispositivo)` | Remove eventuais referências globais do modelo de demonstração (`model`, `modelo`, `logits`, `probas`, `block`, `ffn`) e chama `free()`. |
| `exibir_resultados(perda_manual, perda_torch, perplexidade, vocab_size)` | Exibe a perda manual, a perda via `cross_entropy`, a perplexidade formatada e a interpretação intuitiva frente ao tamanho do vocabulário. |
| `executar(cfg, ids_entradas, ids_alvos, semente)` | Orquestra o fluxo completo do passo: calcula `perda_manual`, `perda_torch` e `perplexidade`, exibe os resultados, libera o modelo de `163M` da memória e retorna os tensores/métricas leves produzidos. |
