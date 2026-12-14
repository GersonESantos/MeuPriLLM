# Passo 41 — Probabilidades dos Tokens-Alvo Antes do Treinamento

No **Passo 40**, colocamos o **`GPTModel(GPT_CONFIG_124M)`** para gerar texto token a token com **`generate_text_simple()`** e observamos na prática que um modelo recém-inicializado ainda produz apenas texto sem sentido. Antes de ensinar esse modelo a ler, precisamos responder a uma pergunta fundamental: **como medir numericamente o quão certo ou errado ele está?** Neste passo, passamos um pequeno lote de **duas sequências de `3` tokens** (`"Alice fell down"` e `"The Mad H"`) acompanhadas de seus **alvos deslocados em `+1` posição** (`" fell down the"` e `" Mad Hatter"`) pelo modelo em modo de avaliação (`model.eval()`), convertemos os *logits* `(2, 3, 50257)` em distribuições de probabilidade via `torch.softmax(..., dim=-1)` e usamos **indexação avançada (*fancy indexing*)** para extrair exatamente a probabilidade que o modelo atribuiu a cada token correto seguinte. O resultado confirma o esperado antes do treinamento: valores na faixa de `~1 em 50.257` (`0,0000199`) — puro chute aleatório.

A ideia central combina três conceitos:

- **Pares entrada $\rightarrow$ alvo deslocados em `+1` (*next-token prediction*):** no treinamento de um LLM autoregressivo, cada posição da sequência de entrada precisa prever o token imediatamente seguinte. Assim, a frase de `4` tokens `"Alice fell down the"` (`[44484, 3214, 866, 262]`) vira a entrada de `3` tokens `[44484, 3214, 866]` (`"Alice fell down"`) e o alvo `[3214, 866, 262]` (`" fell down the"`), oferecendo **3 previsões simultâneas** em uma única passagem direta: após `"Alice"` prever `" fell"`, após `"Alice fell"` prever `" down"` e após `"Alice fell down"` prever `" the"`.
- **De *logits* a probabilidades (`torch.softmax(logits, dim=-1)`):** o modelo devolve um tensor de pontuações brutas `logits` no formato `(2, 3, 50257)`. Aplicar `softmax` ao longo do último eixo (`dim=-1`, o eixo do vocabulário) transforma cada vetor de `50.257` pontuações em uma distribuição de probabilidade válida com valores em $(0, 1)$ que somam exatamente `1,0` — uma distribuição completa para cada uma das `2 × 3 = 6` posições do lote.
- **Extração das probabilidades corretas via *fancy indexing* (`probas[i, [0, 1, 2], targets[i]]`):** em vez de inspecionar todas as `50.257` entradas por posição, indexamos simultaneamente o índice da sequência `i`, as posições `[0, 1, 2]` e os IDs esperados `targets[i]`. O PyTorch pareia elemento a elemento `(0, targets[i][0])`, `(1, targets[i][1])` e `(2, targets[i][2])`, devolvendo diretamente um tensor de `3` probabilidades por sequência — os números que o treinamento precisará empurrar de `~0,00002` para o mais próximo possível de `1,0`.

---

## O que o script faz

O arquivo [`passo41.py`](./passo41.py) mantém a execução completamente autocontida (reaproveitando `GPT_CONFIG_124M`, `MultiHeadAttention`, `LayerNorm`, `GELU`, `FeedForward`, `TransformerBlock` e `GPTModel` dos passos anteriores), calcula a distribuição de probabilidades sobre o vocabulário para duas entradas de `3` tokens e extrai as probabilidades atribuídas aos respectivos tokens-alvo, organizado em seis etapas principais:

1. **Configuração e constantes (`GPT_CONFIG_124M`, `SEMENTE`, `EPSILON`, `FATOR_EXPANSAO`, `CODIFICACAO_BPE`, `IDS_ENTRADAS`, `IDS_ALVOS`)**
   - Reaproveita `GPT_CONFIG_124M` (**Passo 31**), fixa `SEMENTE = 123` e `CODIFICACAO_BPE = "gpt2"`, e define as matrizes `IDS_ENTRADAS` (`[[44484, 3214, 866], [464, 4627, 367]]`) e `IDS_ALVOS` (`[[3214, 866, 262], [4627, 367, 1436]]`) correspondentes às duas frases de exemplo.

2. **Componentes reutilizados (`MultiHeadAttention`, `LayerNorm`, `GELU`, `FeedForward`, `TransformerBlock`, `GPTModel`)**
   - Mantém no próprio arquivo as implementações exatas dos **Passos 30, 33, 34, 35, 37 e 38**, preservando o padrão de scripts independentes que podem ser executados diretamente sem dependências cruzadas entre pastas.

3. **Montagem do lote de entradas e alvos (`carregar_tokenizador`, `criar_modelo_gpt`, `criar_lote_entradas_alvos`)**
   - Carrega o tokenizador BPE oficial do GPT-2 (`50.257` tokens), instancia `GPTModel(GPT_CONFIG_124M)` com `torch.manual_seed(123)` e converte `IDS_ENTRADAS` e `IDS_ALVOS` em dois tensores inteiros `(2, 3)`.

4. **Passagem direta sem gradientes e `softmax` (`calcular_probabilidades`)**
   - Executa `modelo(entradas)` dentro de `with torch.no_grad():`, obtendo `logits` no formato `(2, 3, 50257)`, e aplica `torch.softmax(logits, dim=-1)` para normalizar cada vetor de `50.257` pontuações em probabilidades que somam `1`.

5. **Extração via indexação avançada e exibição (`extrair_probabilidades_alvo`, `exibir_resultados`)**
   - Usa `probas[0, [0, 1, 2], alvos[0]]` e `probas[1, [0, 1, 2], alvos[1]]` para puxar as `3` probabilidades dos tokens corretos em cada sequência, exibe a entrada e a continuação esperada da sequência 1, o formato `(2, 3, 50257)`, os dois tensores de probabilidades-alvo e a linha de referência do chute aleatório (`1/50257 = 0.0000199`).

6. **Orquestração (`executar`)**
   - Reproduz a célula do notebook original com o modelo em modo `modelo.eval()` (mesmo estado em que terminou o **Passo 40**), executa todo o fluxo de avaliação e retorna `(config, tokenizador, modelo, entradas, alvos, logits, probas, probas_alvo_1, probas_alvo_2)`.

---

## Pré-requisitos

- **Python 3.8+** com as bibliotecas **`torch`** (PyTorch) e **`tiktoken`** instaladas (já configuradas no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo41`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo41.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo41.py
```

### Saída esperada

```text
entrada 1 : 'Alice fell down' -> deve continuar: ' fell down the'
formato das probabilidades: (2, 3, 50257)

probabilidade atribuída ao token correto, sequência 1: tensor([1.0332e-05, 9.5400e-06, 9.7464e-06])
probabilidade atribuída ao token correto, sequência 2: tensor([2.1067e-05, 7.2945e-06, 6.8255e-06])

(1/50257 = 0.0000199. Chute aleatório. O modelo ainda não sabe nada.)
```

> **O que observar na saída:**
> - **Mapeamento exato das `6` previsões avaliadas (`2` sequências $\times$ `3` posições):**
>   - **Sequência 1 (`[44484, 3214, 866]` $\rightarrow$ `[3214, 866, 262]`):**
>     - Posição `0` (`'Alice'` $\rightarrow$ `' fell'`, ID `3214`): probabilidade `1.0332e-05` (`~0,00103%`);
>     - Posição `1` (`'Alice fell'` $\rightarrow$ `' down'`, ID `866`): probabilidade `9.5400e-06` (`~0,00095%`);
>     - Posição `2` (`'Alice fell down'` $\rightarrow$ `' the'`, ID `262`): probabilidade `9.7464e-06` (`~0,00097%`).
>   - **Sequência 2 (`[464, 4627, 367]` $\rightarrow$ `[4627, 367, 1436]`):**
>     - Posição `0` (`'The'` $\rightarrow$ `' Mad'`, ID `4627`): probabilidade `2.1067e-05` (`~0,00211%`);
>     - Posição `1` (`'The Mad'` $\rightarrow$ `' H'`, ID `367`): probabilidade `7.2945e-06` (`~0,00073%`);
>     - Posição `2` (`'The Mad H'` $\rightarrow$ `'atter'`, ID `1436`): probabilidade `6.8255e-06` (`~0,00068%`).
> - **Comparação com o chute uniforme (`1 / 50.257 ≈ 0,0000199`):** em um vocabulário de `50.257` tokens, um modelo completamente ignorante distribui a massa de probabilidade quase uniformemente entre todas as opções, resultando em probabilidades da ordem de $10^{-5}$ (`~0,002%`). Todas as `6` probabilidades obtidas estão entre `6,83e-06` e `2,11e-05`, confirmando quantitativamente que o modelo ainda não aprendeu nenhum padrão linguístico.
> - **Por que `probas[0, [0, 1, 2], alvos[0]]` devolve exatamente `3` números:** no PyTorch (assim como no NumPy), passar duas sequências de mesmo comprimento nos eixos `1` e `2` realiza indexação avançada (*fancy indexing*) em pares: `(0, 3214)`, `(1, 866)` e `(2, 262)`. Em vez de retornar uma submatriz `3 × 3`, o tensor é amostrado apenas nos `3` pares exatos `(posição, token_correto)`.
> - **Por que `modelo.eval()` é importante aqui:** no notebook original, o modelo permanece em modo de avaliação desde o **Passo 40**. Manter `modelo.eval()` desativa o *dropout* durante essa inspeção, garantindo que as probabilidades exibidas sejam determinísticas e reproduzíveis a cada execução.
>
> **Por que isso importa:** o objetivo do treinamento de um LLM pode ser resumido em uma única frase a partir dessas duas linhas de saída — **fazer essas probabilidades dos tokens corretos subirem de `~0,00001` para o mais próximo possível de `1,0`**. No próximo passo, combinaremos essas `6` probabilidades em um único número escalar diferenciável — a **perda de entropia cruzada (*cross-entropy loss*)** — para que o otimizador consiga ajustar os `163` milhões de parâmetros na direção certa.

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `MultiHeadAttention` | Subclasse de `torch.nn.Module` (Passo 30) que executa autoatenção causal multicabeças com projeções `Q`/`K`/`V`, máscara triangular em `register_buffer`, *dropout* e `out_proj`. |
| `LayerNorm` | Subclasse de `torch.nn.Module` (Passo 33) que normaliza o último eixo para média `~0` e variância `~1` (`unbiased=False`) com parâmetros treináveis `scale` e `shift`. |
| `GELU` | Subclasse de `torch.nn.Module` (Passo 34) que aplica a aproximação via `tanh` da função de ativação GELU elemento a elemento. |
| `FeedForward` | Subclasse de `torch.nn.Module` (Passo 35) que expande cada token `4×` (`768 -> 3072`), aplica `GELU` e contrai de volta a `768`. |
| `TransformerBlock` | Subclasse de `torch.nn.Module` (Passo 37) que combina atenção multicabeças, rede *Feed-Forward*, duas `LayerNorm` (Pre-LN), *dropout* e duas conexões residuais em um bloco do GPT-2. |
| `GPTModel` | Subclasse de `torch.nn.Module` (Passo 38) que implementa a arquitetura completa do GPT-2 (embeddings de token e de posição, *dropout*, pilha de `12` `TransformerBlock`, `LayerNorm` final e cabeça linear de saída). |
| `carregar_tokenizador(codificacao)` | Carrega o tokenizador BPE oficial do GPT-2 (`50.257` tokens) via `tiktoken.get_encoding`. |
| `criar_modelo_gpt(cfg, semente)` | Instancia `GPTModel` a partir de `cfg`, com suporte opcional a `torch.manual_seed(semente)`. |
| `criar_lote_entradas_alvos(ids_entradas, ids_alvos)` | Converte as listas de IDs das duas entradas de `3` tokens e de seus alvos deslocados em `+1` nos tensores inteiros `(2, 3)`. |
| `calcular_probabilidades(modelo, entradas)` | Executa `modelo(entradas)` dentro de `torch.no_grad()` e aplica `torch.softmax(logits, dim=-1)`, devolvendo `(logits, probas)` no formato `(2, 3, 50257)`. |
| `extrair_probabilidades_alvo(probas, alvos)` | Usa indexação avançada (`probas[i, [0, 1, 2], alvos[i]]`) para extrair as `3` probabilidades atribuídas aos tokens corretos em cada uma das duas sequências. |
| `exibir_resultados(tokenizador, entradas, alvos, probas, probas_alvo_1, probas_alvo_2, vocab_size)` | Imprime a entrada/alvo decodificados da sequência 1, o formato de `probas`, as probabilidades dos tokens corretos das duas sequências e a referência do chute aleatório (`1/50257`). |
| `executar(cfg, ids_entradas, ids_alvos, semente)` | Carrega o BPE, instancia `GPTModel(GPT_CONFIG_124M)` em `model.eval()`, calcula as probabilidades, extrai os acertos dos tokens-alvo, exibe o resumo e retorna todos os artefatos produzidos. |
