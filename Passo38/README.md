# Passo 38 — Modelo GPT Completo (`GPTModel`)

No **Passo 37**, montamos o **`TransformerBlock`** — o "tijolo" definitivo do GPT-2 — e comprovamos que ele preserva exatamente o formato `(b, tokens, 768)` ao combinar atenção causal multicabeças, rede *Feed-Forward*, `LayerNorm` (Pre-LN) e conexões residuais. Neste passo, reunimos finalmente **todas as peças construídas ao longo da jornada** — tokenização BPE (**Passo 13**), embeddings de token e de posição (**Passo 18**), `MultiHeadAttention` (**Passo 30**), `GPT_CONFIG_124M` (**Passo 31**), `LayerNorm` (**Passo 33**), `GELU` (**Passo 34**), `FeedForward` (**Passo 35**) e `TransformerBlock` (**Passo 37**) — na classe completa **`GPTModel(nn.Module)`**. Em cerca de 30 linhas de código, nasce um modelo GPT-2 real de **`163.009.536` parâmetros** capaz de receber um lote de IDs de tokens `(2, 4)` e produzir **`(2, 4, 50257)` logits**: uma pontuação bruta para cada entrada do vocabulário em cada posição da sequência.

A ideia central combina três conceitos:

- **Fluxo completo de ponta a ponta (`IDs -> Embeddings -> 12 Blocos -> LayerNorm -> Logits`):** a entrada `in_idx` de inteiros `(b, tokens)` é primeiro convertida em vetores densos somando `self.tok_emb(in_idx)` ("o que" cada token é) com `self.pos_emb(torch.arange(seq_len, device=in_idx.device))` ("onde" cada token está, somado via *broadcasting*). Depois de passar por `self.drop_emb`, o tensor `(b, tokens, 768)` atravessa a pilha `nn.Sequential(*[TransformerBlock(cfg) for _ in range(12)])`, recebe uma `LayerNorm` final (`self.final_norm`) — indispensável na arquitetura *Pre-LN* — e é projetado por `self.out_head` (`Linear(768, 50257, bias=False)`) no espaço do vocabulário inteiro.
- **Logits em todas as posições simultaneamente (`(2, 4) -> (2, 4, 50257)`):** *logits* são as pontuações brutas (reais positivos ou negativos) que antecedem a função `softmax` (que os transformará em probabilidades que somam `1`). Graças à máscara causal dentro de cada bloco Transformer, a passagem direta calcula a previsão do próximo token para **todas as 4 posições de uma só vez**: a posição `0` enxerga apenas o token `0`, a posição `1` enxerga os tokens `0..1`, e assim por diante até a última posição `3`, que prevê o token seguinte à frase inteira.
- **Portabilidade de dispositivo (`device=in_idx.device`) e escala real (`~163M` parâmetros):** criar o vetor de posições com `torch.arange(seq_len, device=in_idx.device)` garante que os índices posicionais nasçam automaticamente no mesmo dispositivo (CPU ou GPU) em que o lote de entrada estiver alocado. Sem compartilhamento de pesos (*weight tying*) entre `tok_emb` e `out_head`, o modelo totaliza **`163.009.536` parâmetros**; compartilhando essas duas matrizes idênticas de `38.597.376` parâmetros (como no GPT-2 original), o total cai exatamente para os famosos **`124.412.160` (`~124M`)** parâmetros.

---

## O que o script faz

O arquivo [`passo38.py`](./passo38.py) mantém a execução completamente autocontida (reaproveitando `GPT_CONFIG_124M`, `MultiHeadAttention`, `LayerNorm`, `GELU`, `FeedForward` e `TransformerBlock` dos passos anteriores), monta o `GPTModel` completo e executa uma passagem direta sobre duas frases reais tokenizadas via `tiktoken`, organizado em seis etapas principais:

1. **Configuração e constantes (`GPT_CONFIG_124M`, `SEMENTE`, `EPSILON`, `FATOR_EXPANSAO`, `CODIFICACAO_BPE`, `FRASES_EXEMPLO`)**
   - Reaproveita o dicionário `GPT_CONFIG_124M` (**Passo 31**), fixa `SEMENTE = 123`, `CODIFICACAO_BPE = "gpt2"` e define as duas frases de teste (`"Alice fell down the"` e `"The Mad Hatter"`), escolhidas por virarem exatamente `4` tokens cada no BPE do GPT-2.

2. **Componentes reutilizados (`MultiHeadAttention`, `LayerNorm`, `GELU`, `FeedForward`, `TransformerBlock`)**
   - Mantém no próprio arquivo as implementações exatas dos **Passos 30, 33, 34, 35 e 37**, preservando o padrão de scripts independentes que podem ser executados diretamente sem dependências cruzadas entre pastas.

3. **Definição da classe `GPTModel(nn.Module)`**
   - Em `__init__(self, cfg)`, instancia `self.tok_emb`, `self.pos_emb`, `self.drop_emb`, a pilha `self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])`, `self.final_norm` e `self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)`.
   - Em `forward(self, in_idx)`, consulta os embeddings de token e de posição (usando `device=in_idx.device`), aplica `drop_emb(tok_embeds + pos_embeds)`, propaga pelos `12` blocos Transformer e pela `final_norm` e devolve os logits `(b, tokens, vocab_size)`.

4. **Carregamento do tokenizador BPE e montagem do lote (`carregar_tokenizador`, `criar_lote_exemplo`)**
   - Carrega o tokenizador oficial do GPT-2 via `tiktoken.get_encoding("gpt2")`, converte cada frase de `FRASES_EXEMPLO` em um tensor 1-D de IDs inteiros e empilha os dois vetores com `torch.stack(..., dim=0)` formando o lote `(2, 4)`.

5. **Instanciação reproduzível e exibição dos resultados (`criar_modelo_gpt`, `exibir_resultados`)**
   - Fixa `torch.manual_seed(123)` antes de criar `GPTModel(GPT_CONFIG_124M)` e executar `modelo(lote)`, e imprime lado a lado o formato do lote de entrada `(2, 4)` e o formato do tensor de logits de saída `(2, 4, 50257)`.

6. **Orquestração (`executar`)**
   - Reproduz a sequência exata do notebook original, executa a passagem direta completa sobre o lote BPE, exibe o resumo no terminal e retorna `(config, tokenizador, modelo, lote, logits)` para eventual inspeção ou reutilização.

---

## Pré-requisitos

- **Python 3.8+** com as bibliotecas **`torch`** (PyTorch) e **`tiktoken`** instaladas (já configuradas no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo38`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo38.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo38.py
```

### Saída esperada

```text
entrada: (2, 4)  2 frases x 4 tokens
saída  : (2, 4, 50257)  2 x 4 x 50,257

Para CADA posição, o modelo gera uma pontuação para CADA próximo token possível.
```

> **O que observar na saída:**
> - **Por que `"The Mad Hatter"` (3 palavras) também tem exatamente `4` tokens:** o tokenizador BPE do GPT-2 (`tiktoken`) divide `"Alice fell down the"` em `['Alice', ' fell', ' down', ' the']` (IDs `[44484, 3214, 866, 262]`) e `"The Mad Hatter"` em `['The', ' Mad', ' H', 'atter']` (IDs `[464, 4627, 367, 1436]`). Como ambas resultam em `4` tokens, `torch.stack(..., dim=0)` consegue empilhá-las em uma matriz retangular `(2, 4)` sem precisar de preenchimento (*padding*).
> - **O significado do tensor de saída `(2, 4, 50257)`:** são `2` frases $\times$ `4` posições $\times$ `50.257` pontuações brutas (*logits*), totalizando `402.056` números reais produzidos em uma única passagem direta. Para prever o próximo token após `"Alice fell down the"`, basta olhar o vetor de `50.257` logits na posição `logits[0, -1, :]` (último token da primeira frase) — mas, como os pesos ainda são aleatórios, essas pontuações só produzirão texto coerente depois do treinamento ou do carregamento dos pesos pré-treinados do GPT-2.
> - **De onde vêm exatamente os `163.009.536` parâmetros do `GPTModel`:**
>   - `self.tok_emb` (`Embedding(50257, 768)`): $50.257 \times 768 = 38.597.376$ parâmetros;
>   - `self.pos_emb` (`Embedding(1024, 768)`): $1.024 \times 768 = 786.432$ parâmetros;
>   - `self.drop_emb` (`Dropout(0.1)`): $0$ parâmetros treináveis;
>   - `self.trf_blocks` (`12 × TransformerBlock`): $12 \times 7.085.568 = 85.026.816$ parâmetros (**Passo 37**);
>   - `self.final_norm` (`LayerNorm(768)`): `scale` ($768$) $+$ `shift` ($768$) $= 1.536$ parâmetros;
>   - `self.out_head` (`Linear(768, 50257, bias=False)`): $768 \times 50.257 = 38.597.376$ parâmetros;
>   - **Total no `GPTModel`:** $38.597.376 + 786.432 + 85.026.816 + 1.536 + 38.597.376 = 163.009.536$ parâmetros (ou $124.412.160 \approx 124\text{M}$ quando `tok_emb` e `out_head` compartilham a mesma matriz de pesos via *weight tying*).
> - **Por que `nn.Sequential(*[...])` usa o operador `*`:** `nn.Sequential` espera receber os módulos como argumentos posicionais separados (`nn.Sequential(b0, b1, ..., b11)`), e não uma lista Python única. O operador de desempacotamento `*` expande a *list comprehension* de `12` blocos diretamente nos argumentos posicionais de `nn.Sequential`.
>
> **Por que isso importa:** a arquitetura inteira do nosso LLM está oficialmente concluída e funcionando de ponta a ponta. Com `GPTModel` recebendo IDs de tokens e retornando logits para todo o vocabulário, os próximos passos poderão inspecionar em detalhe o orçamento de memória e parâmetros desse modelo e implementar o laço de geração de texto (*autoregressive decoding*) que transforma esses logits em novas palavras.

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `MultiHeadAttention` | Subclasse de `torch.nn.Module` (Passo 30) que executa autoatenção causal multicabeças com projeções `Q`/`K`/`V`, máscara triangular em `register_buffer`, *dropout* e `out_proj`. |
| `LayerNorm` | Subclasse de `torch.nn.Module` (Passo 33) que normaliza o último eixo para média `~0` e variância `~1` (`unbiased=False`) com parâmetros treináveis `scale` e `shift`. |
| `GELU` | Subclasse de `torch.nn.Module` (Passo 34) que aplica a aproximação via `tanh` da função de ativação GELU elemento a elemento. |
| `FeedForward` | Subclasse de `torch.nn.Module` (Passo 35) que expande cada token `4×` (`768 -> 3072`), aplica `GELU` e contrai de volta a `768`. |
| `TransformerBlock` | Subclasse de `torch.nn.Module` (Passo 37) que combina atenção multicabeças, rede *Feed-Forward*, duas `LayerNorm` (Pre-LN), *dropout* e duas conexões residuais em um bloco do GPT-2. |
| `GPTModel` | Subclasse de `torch.nn.Module` que implementa a arquitetura completa do GPT-2 (embeddings de token e de posição, *dropout*, pilha de `12` `TransformerBlock`, `LayerNorm` final e cabeça linear de saída). |
| `GPTModel.__init__(cfg)` | Instancia `tok_emb`, `pos_emb`, `drop_emb`, `trf_blocks` (`nn.Sequential` com `n_layers` blocos), `final_norm` e `out_head` a partir de `cfg`. |
| `GPTModel.forward(in_idx)` | Converte IDs `(b, tokens)` em embeddings somados às posições no mesmo dispositivo, propaga pelos `12` blocos Transformer e pela `final_norm`, retornando logits `(b, tokens, vocab_size)`. |
| `carregar_tokenizador(codificacao)` | Carrega o tokenizador BPE oficial do GPT-2 (`50.257` tokens) via `tiktoken.get_encoding`. |
| `criar_modelo_gpt(cfg, semente)` | Instancia `GPTModel` a partir de `cfg`, com suporte opcional a `torch.manual_seed(semente)`. |
| `criar_lote_exemplo(frases, tokenizador)` | Codifica as frases em tensores 1-D de IDs BPE e os empilha com `torch.stack(..., dim=0)` formando o lote `(2, 4)`. |
| `exibir_resultados(lote, logits)` | Imprime os formatos de entrada `(2, 4)` e de saída de logits `(2, 4, 50257)` acompanhados da nota explicativa sobre a pontuação por posição. |
| `executar(cfg, frases, semente)` | Carrega o BPE, fixa a semente, instancia `GPTModel(GPT_CONFIG_124M)`, executa sobre o lote `(2, 4)`, exibe os resultados e retorna `(config, tokenizador, modelo, lote, logits)`. |
