# Passo 44 — Funções Auxiliares de Perda (`calc_loss_batch` e `calc_loss_loader`)

No **Passo 43**, fatiamos *Alice's Adventures in Wonderland* na proporção **90/10** em conjunto de **treino** (`129.658` caracteres / `39.927` tokens BPE) e conjunto de **validação** (`14.407` caracteres / `4.419` tokens BPE). Antes de entrar no laço de treinamento propriamente dito, precisamos encapsular o cálculo da perda de entropia cruzada (**Passo 42**) em **duas funções auxiliares reutilizáveis** que o treino e a avaliação chamarão centenas de vezes: **`calc_loss_batch`** (calcula a perda de **um único lote**, devolvendo um tensor escalar pronto para `loss.backward()`) e **`calc_loss_loader`** (calcula a **perda média sobre um `DataLoader` inteiro** ou sobre seus primeiros `num_batches` lotes, devolvendo um `float` Python). Neste passo, implementamos essas duas funções e as validamos sobre os *DataLoaders* de treino e validação de *Alice* usando um `GPTModel` não treinado com janela de contexto de `256` tokens.

A ideia central combina quatro conceitos:

- **Sincronização de dispositivo (`input_batch.to(device)` e `target_batch.to(device)`):** no PyTorch, o modelo e seus tensores de entrada/alvo **precisam residir no mesmo dispositivo** (`cuda`, `mps` ou `cpu`). Como o `DataLoader` entrega tensores na memória principal (CPU) por padrão, `calc_loss_batch` move explicitamente `input_batch` e `target_batch` com `.to(device)` antes de chamar `model(input_batch)`, evitando o clássico `RuntimeError: Expected all tensors to be on the same device`.
- **Tensor escalar diferenciável em `calc_loss_batch`:** a função executa `logits = model(input_batch)` (`(b, tokens, vocab_size)`), achata lote e tokens com `logits.flatten(0, 1)` (`(b * tokens, vocab_size)`) e `target_batch.flatten()` (`(b * tokens,)`), e devolve `torch.nn.functional.cross_entropy(...)` **como tensor PyTorch** — preservando o grafo de autograd quando chamada durante o treinamento (permitindo `loss.backward()`).
- **Acumulação segura de memória via `.item()` em `calc_loss_loader`:** ao avaliar a perda média de vários lotes, nunca devemos somar tensores com grafo de gradientes anexado (`total_loss += loss`), pois isso acumularia grafos na VRAM/RAM até estourar a memória. Chamar `.item()` extrai um **`float` Python puro**, descartando qualquer referência ao grafo de cada lote após o cálculo; somar `num_batches` escalares e dividir por `num_batches` produz a média:
  $$\overline{\mathcal{L}} = \frac{1}{M}\sum_{i=1}^{M} \mathcal{L}_i$$
- **Controle de custo (`num_batches`) e proteção contra *DataLoader* vazio (`nan`):** durante o treinamento, avaliar o conjunto inteiro de treino a cada poucos passos seria lento demais; o parâmetro opcional `num_batches` permite estimar a perda média sobre apenas os primeiros `min(num_batches, len(data_loader))` lotes (ou todos, quando `num_batches=None`). Além disso, `if len(data_loader) == 0: return float("nan")` evita `ZeroDivisionError` caso algum *DataLoader* fique vazio (por exemplo, quando um texto curto somado a `drop_last=True` descarta o único lote incompleto).

---

## O que o script faz

O arquivo [`passo44.py`](./passo44.py) mantém a execução completamente autocontida (reaproveitando `pick_device` e `free` do **Passo 02**, o carregamento/limpeza de *Alice* do **Passo 04**, o tokenizador BPE do **Passo 13**, `GPTDataset`/`criar_dataloader` do **Passo 16**, a arquitetura `GPTModel` dos **Passos 30–38** e a divisão 90/10 do **Passo 43**), implementa `calc_loss_batch` e `calc_loss_loader` e valida seu comportamento de ponta a ponta, organizado em seis etapas principais:

1. **Constantes e configuração (`GPT_CONFIG_124M`, `PROPORCAO_TREINO`, `SEMENTE`, `TAMANHO_LOTE`, `NUM_LOTES_AVALIACAO`)**
   - Mantém os hiperparâmetros do GPT-2 pequeno (**Passo 31**) ajustando `context_length` para `256` tokens (alinhado ao treinamento compacto sobre *Alice* antecipado no **Passo 43**), com `TAMANHO_LOTE = 2` e `NUM_LOTES_AVALIACAO = 2` para validação rápida.

2. **Infraestrutura reutilizada (`pick_device`, `free`, carregamento de *Alice*, `GPTDataset`, `criar_dataloader`, `GPTModel`)**
   - Mantém no próprio arquivo as peças exatas dos passos anteriores para que `passo44.py` rode de forma independente sem importações entre pastas, reaproveitando automaticamente o `alice.txt` em cache de `Passo43` até `Passo04`.

3. **Funções centrais da célula (`calc_loss_batch`, `calc_loss_loader`)**
   - `calc_loss_batch(input_batch, target_batch, model, device)` transfere o lote para `device`, calcula `logits = model(input_batch)` e retorna `torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())`.
   - `calc_loss_loader(data_loader, model, device, num_batches=None)` trata o caso vazio devolvendo `float("nan")`, limita a iteração a `min(num_batches, len(data_loader))` lotes (ou todos quando `num_batches is None`), acumula `calc_loss_batch(...).item()` e devolve `total_loss / num_batches`.

4. **Montagem dos *DataLoaders* e do modelo (`criar_loaders_alice`, `criar_modelo_gpt`)**
   - Constrói `train_loader` (`77` lotes de formato `(2, 256)`, `drop_last=True`) e `val_loader` (`9` lotes, `drop_last=False`) sobre as fatias 90/10 de *Alice* com janelas contíguas sem sobreposição (`max_length = stride = 256`).
   - Instancia `GPTModel` com `SEMENTE = 123`, move os pesos para o dispositivo detectado (`cuda`, `mps` ou `cpu`) e coloca o modelo em `modelo.eval()` (desligando o *dropout* para avaliação determinística).

5. **Validação prática e exibição (`exibir_resultados`)**
   - Dentro de `with torch.no_grad():`, compara `calc_loss_batch` no 1º lote com `calc_loss_loader(..., num_batches=1)` para confirmar concordância exata, avalia `calc_loss_loader` sobre treino e validação (`num_batches=2`) exibindo perda e perplexidade ($e^{\text{perda}}$), e valida o retorno `nan` em um `DataLoader([])` vazio.

6. **Orquestração e limpeza de memória (`executar`)**
   - Executa todo o fluxo de verificação, libera o modelo da memória com `del modelo` + `free(dispositivo=dispositivo)` ao encerrar e retorna `(config, dispositivo, train_loader, val_loader, perda_primeiro_lote, perda_treino, perda_validacao, perda_loader_vazio)`.

---

## Pré-requisitos

- **Python 3.8+** com as bibliotecas **`torch`** (PyTorch) e **`tiktoken`** instaladas (já configuradas no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo44`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo44.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo44.py
```

### Saída esperada

```text
Dispositivo ativo:               cuda
Lotes no train_loader:           77  (formato do 1º lote: (2, 256))
Lotes no val_loader:             9

calc_loss_batch (1º lote treino):               10.9972
calc_loss_loader (treino, num_batches=1):       10.9972
calc_loss_loader (treino, num_batches=2):       10.9930  (perplexidade: 59,456)
calc_loss_loader (validação, num_batches=2):    10.9693  (perplexidade: 58,066)
calc_loss_loader (DataLoader vazio):            nan  (isnan=True)
```

*(Observação: em máquinas sem GPU NVIDIA, `Dispositivo ativo` aparecerá como `cpu` ou `mps`, podendo haver diferenças minúsculas na última casa decimal devido à ordem das operações de ponto flutuante entre CPU e GPU.)*

> **O que observar na saída:**
> - **Contagem exata de lotes a partir da divisão 90/10 do Passo 43:**
>   - No treino (`39.927` tokens BPE), janelas sem sobreposição de `256` tokens produzem `155` exemplos (`range(0, 39927 - 256, 256)`). Com `batch_size = 2` e `drop_last = True`, obtemos exatamente **`77` lotes** completos de formato `(2, 256)` (descartando a 155ª janela isolada);
>   - Na validação (`4.419` tokens BPE), obtemos `17` exemplos (`range(0, 4419 - 256, 256)`). Com `batch_size = 2` e `drop_last = False`, obtemos exatamente **`9` lotes** (`8` lotes `(2, 256)` mais `1` lote final `(1, 256)`).
> - **Concordância exata entre `calc_loss_batch` e `calc_loss_loader(..., num_batches=1)` (`10.9972`):** como `train_loader` foi criado sem embaralhamento nesta verificação (`shuffle=False`), o primeiro lote avaliado isoladamente por `calc_loss_batch` produz exatamente o mesmo número retornado por `calc_loss_loader` limitado a `1` lote.
> - **Perda inicial em torno de `~10,97–10,99` (perplexidade `~58.000–59.500`):** assim como vimos no **Passo 42**, um chute perfeitamente uniforme sobre `50.257` tokens teria perda $\ln(50.257) \approx 10,825$ (perplexidade `50.257`). Um `GPTModel` recém-inicializado apresenta perda ligeiramente acima disso tanto no treino (`10.9930`) quanto na validação (`10.9693`), pois seus pesos aleatórios ainda erram com leve excesso de confiança — e, antes do treinamento, o erro em treino e validação é praticamente idêntico porque o modelo ainda não viu nenhum dos dois conjuntos.
> - **Proteção contra *DataLoader* vazio (`nan`, `isnan=True`):** ao passar `DataLoader([])` (`len(data_loader) == 0`), `calc_loss_loader` retorna `float("nan")` imediatamente sem dividir por zero.
> - **Por que `with torch.no_grad():` e `modelo.eval()` ficam fora de `calc_loss_batch`:** manter `calc_loss_batch` sem `torch.no_grad()` é intencional! Durante o **passo de treinamento**, precisamos chamar `loss = calc_loss_batch(...)` seguido de `loss.backward()` para calcular os gradientes; já durante a **avaliação** (como em `calc_loss_loader`), o chamador envolve a chamada em `modelo.eval()` e `with torch.no_grad():` para economizar memória e desativar o *dropout*.
>
> **Por que isso importa:** `calc_loss_batch` e `calc_loss_loader` formam o **termômetro oficial do treinamento**. A primeira fornece a perda diferenciável usada pelo otimizador em cada passo de gradiente; a segunda permite medir periodicamente a perda média de treino e de validação em segundos, acompanhando se o modelo está realmente aprendendo a língua ou começando a decorar (*overfitting*) o texto de *Alice*.

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `pick_device()` | Seleciona automaticamente o melhor dispositivo disponível (`cuda`, `mps` no PyTorch $\ge 2.9$, ou `cpu`), reaproveitado do Passo 02. |
| `free(dispositivo)` | Executa `gc.collect()` e limpa o cache da GPU (`torch.cuda.empty_cache` ou `torch.mps.empty_cache`) para devolver memória ao sistema (Passo 02). |
| `criar_contexto_ssl()` | Cria contexto TLS usando os certificados nativos do sistema operacional (`truststore`) com fallback padrão (Passo 04). |
| `baixar_livro(url, caminho)` | Baixa o arquivo do livro uma única vez e guarda em cache no disco, pulando se já existir (Passo 04). |
| `limpar_gutenberg(texto_bruto)` | Remove avisos legais, cabeçalho, rodapé e sumário do Projeto Gutenberg, devolvendo apenas a história (Passo 04). |
| `carregar_alice(diretorio)` | Localiza (ou baixa) `alice.txt` reaproveitando passos anteriores (`Passo43` até `Passo04`) e devolve o texto limpo. |
| `carregar_tokenizador(codificacao)` | Carrega e retorna o tokenizador BPE oficial do GPT-2 (`50.257` tokens) via `tiktoken.get_encoding` (Passo 13). |
| `dividir_treino_validacao(texto, proporcao_treino)` | Fatia o texto limpo por caracteres na proporção `90/10` em `(dados_treino, dados_validacao, indice_corte)` (Passo 43). |
| `GPTDataset` | Subclasse de `torch.utils.data.Dataset` (Passo 16) que desliza uma janela sobre o texto tokenizado gerando pares `(entrada, alvo)` deslocados em `+1` token. |
| `criar_dataloader(texto, ...)` | Constrói um `GPTDataset` e o envolve em um `DataLoader` do PyTorch com `batch_size`, `max_length`, `stride`, `shuffle` e `drop_last` configuráveis (Passo 16). |
| `MultiHeadAttention` | Subclasse de `torch.nn.Module` (Passo 30) que executa autoatenção causal multicabeças com projeções `Q`/`K`/`V`, máscara triangular em `register_buffer`, *dropout* e `out_proj`. |
| `LayerNorm` | Subclasse de `torch.nn.Module` (Passo 33) que normaliza o último eixo para média `~0` e variância `~1` (`unbiased=False`) com parâmetros treináveis `scale` e `shift`. |
| `GELU` | Subclasse de `torch.nn.Module` (Passo 34) que aplica a aproximação via `tanh` da função de ativação GELU elemento a elemento. |
| `FeedForward` | Subclasse de `torch.nn.Module` (Passo 35) que expande cada token `4×` (`768 -> 3072`), aplica `GELU` e contrai de volta a `768`. |
| `TransformerBlock` | Subclasse de `torch.nn.Module` (Passo 37) que combina atenção multicabeças, rede *Feed-Forward*, duas `LayerNorm` (Pre-LN), *dropout* e duas conexões residuais em um bloco do GPT-2. |
| `GPTModel` | Subclasse de `torch.nn.Module` (Passo 38) que implementa a arquitetura completa do GPT-2 (embeddings de token e de posição, *dropout*, pilha de `12` `TransformerBlock`, `LayerNorm` final e cabeça linear de saída). |
| `calc_loss_batch(input_batch, target_batch, model, device)` | Move `input_batch` e `target_batch` para `device`, executa `model(input_batch)` e devolve a perda de entropia cruzada achatada como tensor escalar diferenciável. |
| `calc_loss_loader(data_loader, model, device, num_batches)` | Percorre o `data_loader` até `num_batches` lotes (ou todos, se `None`), acumula `calc_loss_batch(...).item()` e retorna a perda média em `float` Python (ou `nan` se vazio). |
| `criar_modelo_gpt(cfg, semente, dispositivo)` | Instancia `GPTModel` a partir de `cfg` com semente opcional e o move para `dispositivo`. |
| `criar_loaders_alice(dados_treino, dados_validacao, tokenizador, context_length, batch_size)` | Constrói `train_loader` e `val_loader` sobre a divisão 90/10 de *Alice* usando janelas contíguas de comprimento `context_length`. |
| `exibir_resultados(...)` | Imprime o dispositivo ativo, o número de lotes, a comparação `calc_loss_batch` vs. `calc_loss_loader`, as perdas/perplexidades de treino e validação e o teste do *DataLoader* vazio. |
| `executar(...)` | Orquestra carregamento de *Alice* (90/10), criação dos *DataLoaders* e do `GPTModel`, validação de `calc_loss_batch` e `calc_loss_loader`, exibição do resumo e liberação de memória via `free()`. |
