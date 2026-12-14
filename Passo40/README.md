# Passo 40 — Geração de Texto Autoregressiva (`generate_text_simple`)

No **Passo 39**, fizemos a auditoria quantitativa completa do nosso **`GPTModel(GPT_CONFIG_124M)`** — confirmando os **`163.009.536` parâmetros** treináveis, a origem do famoso número **`"124M"`** via *weight tying* (`124.412.160`) e o consumo de **`621,8 MB`** em `float32`. Neste passo, colocamos o modelo para **gerar texto token a token** pela primeira vez: implementamos **`generate_text_simple()`** (o laço de geração autoregressiva em versão **gulosa** / *greedy*) e os dois utilitários de conversão **`text_to_token_ids()`** e **`token_ids_to_text()`**, colocamos o modelo em modo de avaliação (`model.eval()`) e o fazemos completar `"Alice fell down the"` com `10` novos tokens. Como o modelo ainda não foi treinado, a saída é puro absurdo — exatamente o comportamento esperado antes de ensiná-lo a ler.

A ideia central combina três conceitos:

- **Laço autoregressivo em decodificação gulosa (*greedy decoding*):** um LLM gera texto **um token por vez**, realimentando a própria saída como entrada da iteração seguinte. Em cada passo de `generate_text_simple`, recortamos a sequência aos últimos `context_size` tokens (`idx[:, -context_size:]`), rodamos `model(idx_cond)` obtendo `(b, tokens, 50257)`, pegamos apenas os *logits* da **última posição** (`logits[:, -1, :]`), convertemos essas pontuações em probabilidades com `torch.softmax(..., dim=-1)`, escolhemos o índice de maior probabilidade com `torch.argmax(..., dim=-1, keepdim=True)` e concatenamos esse novo token ao final da sequência (`torch.cat((idx, idx_next), dim=1)`).
- **Conversão texto $\leftrightarrow$ tensor em lote (`text_to_token_ids` e `token_ids_to_text`):** módulos do PyTorch como `GPTModel` sempre esperam uma dimensão de lote (*batch*) no eixo `0`, mesmo quando geramos texto para uma única frase. Por isso, `text_to_token_ids` codifica a string com o tokenizador BPE do GPT-2 (permitindo `"<|endoftext|>"`) e chama `.unsqueeze(0)` para transformar `(tokens,)` em `(1, tokens)`; no caminho de volta, `token_ids_to_text` chama `.squeeze(0).tolist()` para remover o eixo de lote e decodificar os IDs novamente em texto legível.
- **Modo de avaliação (`model.eval()`) e inferência sem gradientes (`torch.no_grad()`):** durante a geração estamos apenas **prevendo**, não treinando. Chamar `model.eval()` desliga todas as camadas de *dropout* (`drop_emb`, `att.dropout` e `drop_shortcut`), garantindo que a previsão gulosa seja completamente determinística; envolver a chamada ao modelo em `with torch.no_grad():` instrui o PyTorch a não construir o grafo de *autograd*, economizando memória e acelerando cada passo da geração.

---

## O que o script faz

O arquivo [`passo40.py`](./passo40.py) mantém a execução completamente autocontida (reaproveitando `GPT_CONFIG_124M`, `MultiHeadAttention`, `LayerNorm`, `GELU`, `FeedForward`, `TransformerBlock` e `GPTModel` dos passos anteriores), implementa o laço de geração gulosa e executa a primeira geração de texto do nosso GPT-2 ainda não treinado, organizado em seis etapas principais:

1. **Configuração e constantes (`GPT_CONFIG_124M`, `SEMENTE`, `EPSILON`, `FATOR_EXPANSAO`, `CODIFICACAO_BPE`, `TOKENS_ESPECIAIS_PERMITIDOS`, `PROMPT_INICIAL`, `MAX_NOVOS_TOKENS`)**
   - Reaproveita `GPT_CONFIG_124M` (**Passo 31**), fixa `SEMENTE = 123`, `CODIFICACAO_BPE = "gpt2"`, `TOKENS_ESPECIAIS_PERMITIDOS = {"<|endoftext|>"}`, o prompt inicial `"Alice fell down the"` e o horizonte de geração `MAX_NOVOS_TOKENS = 10`.

2. **Componentes reutilizados (`MultiHeadAttention`, `LayerNorm`, `GELU`, `FeedForward`, `TransformerBlock`, `GPTModel`)**
   - Mantém no próprio arquivo as implementações exatas dos **Passos 30, 33, 34, 35, 37 e 38**, preservando o padrão de scripts independentes que podem ser executados diretamente sem dependências cruzadas entre pastas.

3. **Laço de geração gulosa (`generate_text_simple`)**
   - Repete `max_new_tokens` vezes o ciclo: recorta a entrada em `idx[:, -context_size:]`, calcula os *logits* dentro de `with torch.no_grad():`, extrai apenas a última posição `logits[:, -1, :]`, aplica `torch.softmax`, seleciona o token vencedor com `torch.argmax(..., keepdim=True)` e concatena `idx_next` à sequência via `torch.cat`.

4. **Utilitários de conversão entre texto e tensores (`text_to_token_ids`, `token_ids_to_text`)**
   - `text_to_token_ids` codifica uma string via `tiktoken` com `allowed_special={"<|endoftext|>"}` e adiciona a dimensão de lote `(1, tokens)` usando `.unsqueeze(0)`.
   - `token_ids_to_text` remove a dimensão de lote com `.squeeze(0)`, converte o tensor em lista Python (`.tolist()`) e devolve a string decodificada pelo BPE.

5. **Carregamento do tokenizador, instanciação do modelo e exibição (`carregar_tokenizador`, `criar_modelo_gpt`, `exibir_resultados`)**
   - Carrega o tokenizador BPE oficial do GPT-2 (`50.257` tokens), instancia `GPTModel(GPT_CONFIG_124M)` com `torch.manual_seed(123)` e imprime o texto gerado seguido da explicação de por que um modelo com `163` milhões de pesos aleatórios ainda não sabe produzir linguagem coerente.

6. **Orquestração (`executar`)**
   - Reproduz exatamente a célula do notebook original: coloca o modelo em `modelo.eval()`, converte `"Alice fell down the"` em `(1, 4)`, chama `generate_text_simple` para gerar `10` novos tokens (`(1, 14)`), decodifica e exibe o texto resultante, retornando `(config, tokenizador, modelo, ids_entrada, ids_saida, texto_gerado)`.

---

## Pré-requisitos

- **Python 3.8+** com as bibliotecas **`torch`** (PyTorch) e **`tiktoken`** instaladas (já configuradas no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo40`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo40.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo40.py
```

### Saída esperada

```text
🤖 Um modelo não treinado de 124M de parâmetros diz:

   Alice fell down the Forsaken minimizing inspecting globalizationinkakis squares StreamStudart

Puro absurdo — exatamente como deveria ser. Cada um daqueles 163 milhões
de parâmetros é, no momento, um número aleatório. Ele ainda não leu nada.

Próximo passo: ensiná-lo a ler.
```

> **O que observar na saída:**
> - **Evolução exata dos formatos ao longo das `10` iterações (`(1, 4) -> (1, 14)`):**
>   - `text_to_token_ids("Alice fell down the", bpe)` produz o tensor `(1, 4)` com os IDs `[44484, 3214, 866, 262]` (`['Alice', ' fell', ' down', ' the']`);
>   - A cada volta do `for`, `model(idx_cond)` devolve `(1, t, 50257)`, mas apenas a última fatia `logits[:, -1, :]` (`(1, 50257)`) importa para prever o token `t + 1`;
>   - Após `10` passos com semente `123` e `model.eval()`, o modelo anexa os IDs `[49116, 41366, 49889, 39155, 676, 27321, 24438, 13860, 13007, 433]`, que decodificam para `[' Forsaken', ' minimizing', ' inspecting', ' globalization', 'ink', 'akis', ' squares', ' Stream', 'Stud', 'art']`, resultando no tensor final `(1, 14)`.
> - **Por que `idx[:, -context_size:]` é essencial:** a tabela de embeddings posicionais `self.pos_emb` (`Embedding(1024, 768)`) possui apenas `1.024` linhas (`0..1023`). Se a sequência ultrapassasse `context_length`, `pos_emb(torch.arange(seq_len))` dispararia um erro de índice fora dos limites; fatiar sempre os últimos `context_size` tokens mantém o laço seguro para gerações longas.
> - **Por que chamar `torch.softmax` antes de `torch.argmax`:** como a função `softmax` é estritamente crescente (monotônica), o maior *logit* sempre corresponde à maior probabilidade — ou seja, `argmax(logits)` daria exatamente o mesmo índice que `argmax(softmax(logits))`. Mantemos o passo explícito de `softmax` porque ele transforma as pontuações brutas em uma distribuição de probabilidade válida, preparando o terreno para estratégias de amostragem mais ricas (como **temperatura** e ***top-k***) nos próximos passos.
> - **Por que `model.eval()` muda o comportamento:** sem `model.eval()`, as camadas de *dropout* continuam zerando `10%` das ativações aleatoriamente a cada passo da geração, tornando a saída não determinística e mais ruidosa. Em modo de avaliação, o mesmo prompt com os mesmos pesos gera sempre a mesma continuação.
> - **Por que o texto ainda é puro absurdo:** toda a mecânica do LLM — tokenização BPE, embeddings, `12` blocos Transformer, cabeça de *logits* e laço autoregressivo — já funciona de ponta a ponta, mas os **`163.009.536` parâmetros** ainda contêm apenas números aleatórios da inicialização. O modelo ainda não leu uma única frase.
>
> **Por que isso importa:** `generate_text_simple()` fecha o ciclo completo de inferência de um LLM — entrar com texto humano e sair com novos tokens previstos pelo modelo. A partir do próximo passo, poderemos usar exatamente essa mesma função como "termômetro" visual durante o treinamento, acompanhando a saída evoluir de puro ruído aleatório até frases coerentes no estilo de *Alice no País das Maravilhas*.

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
| `generate_text_simple(model, idx, max_new_tokens, context_size)` | Executa o laço de geração autoregressiva gulosa (*greedy*): recorta o contexto, calcula logits sem gradientes, seleciona o token de maior probabilidade via `softmax` + `argmax` e o concatena à sequência. |
| `text_to_token_ids(text, tokenizer, allowed_special)` | Codifica uma string via BPE (`allowed_special={"<|endoftext|>"}`) e adiciona o eixo de lote com `.unsqueeze(0)`, devolvendo um tensor `(1, tokens)`. |
| `token_ids_to_text(token_ids, tokenizer)` | Remove o eixo de lote com `.squeeze(0)`, converte os IDs em lista Python e decodifica o tensor `(1, tokens)` de volta para texto. |
| `carregar_tokenizador(codificacao)` | Carrega o tokenizador BPE oficial do GPT-2 (`50.257` tokens) via `tiktoken.get_encoding`. |
| `criar_modelo_gpt(cfg, semente)` | Instancia `GPTModel` a partir de `cfg`, com suporte opcional a `torch.manual_seed(semente)`. |
| `exibir_resultados(texto_gerado)` | Imprime o texto gerado pelo modelo não treinado acompanhado da nota explicativa sobre os `163` milhões de parâmetros ainda aleatórios. |
| `executar(cfg, prompt, max_novos_tokens, semente)` | Carrega o BPE, instancia `GPTModel(GPT_CONFIG_124M)` em `model.eval()`, gera `max_novos_tokens` a partir de `prompt`, exibe a saída e retorna `(config, tokenizador, modelo, ids_entrada, ids_saida, texto_gerado)`. |
