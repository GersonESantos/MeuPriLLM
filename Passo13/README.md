# Passo 13 — Tokenizador BPE do GPT-2 (`tiktoken`) e Visualização de Tokens

No **Passo 12**, evitamos o `KeyError` do `SimpleTokenizerV1` trocando palavras desconhecidas por `<|unk|>`, mas vimos o problema dessa abordagem: toda palavra fora do livro vira a mesma massa genérica e o modelo perde completamente a informação. Neste passo, substituímos o tokenizador artesanal pelo **tokenizador BPE (*Byte Pair Encoding*) real do GPT-2**, carregado via **`tiktoken`**, e visualizamos exatamente onde os cortes acontecem.

A ideia central combina três conceitos:

- **Tokenização por subpalavras (BPE) em nível de bytes:** o vocabulário do GPT-2 tem **50.257 tokens** (palavras frequentes inteiras, pedaços reutilizáveis de palavras e todos os 256 bytes possíveis). Por isso, **nenhuma entrada gera `<|unk|>`** — até palavras inventadas, gigantes ou emojis são fatiados em partes conhecidas e reconstruídos sem perda.
- **Espaços preservados no próprio token:** em vez de descartar espaços como fazíamos com `re.split`, o BPE do GPT-2 costuma manter o espaço colado ao **início** da palavra seguinte (`' ordered'`, `' pizza'`).
- **Visualização explícita dos cortes:** decodificando cada ID isoladamente (`tokenizador.decode([i])`), enxergamos cada pedaço separado no terminal e em caixas coloridas HTML (inspiradas na paleta do País das Maravilhas), exatamente como no notebook original.

---

## O que o script faz

O arquivo [`passo13.py`](./passo13.py) executa quatro etapas principais:

1. **Carregamento do tokenizador BPE do GPT-2 (`carregar_tokenizador`)**
   - Chama `tiktoken.get_encoding("gpt2")` e obtém o tokenizador real do GPT-2 com `50.257` tokens (`bpe.n_vocab`).

2. **Codificação e corte individual por token (`tokenizar_bpe`)**
   - Codifica cada texto com `tokenizador.encode(texto, allowed_special={"<|endoftext|>"})`, liberando o token especial `<|endoftext|>` caso apareça na entrada.
   - Decodifica cada ID individualmente (`[tokenizador.decode([i]) for i in ids]`) para expor exatamente cada fatia gerada pelo BPE.

3. **Visualização no terminal e em HTML (`gerar_html_tokens`, `exibir_html_notebook`, `exibir_tokens` / `show_tokens` e `salvar_visualizacao_html`)**
   - `gerar_html_tokens` monta o bloco HTML com uma caixa colorida por token (usando a paleta pastel `PALETA` e `html.escape` para exibir tokens como `<|endoftext|>` com segurança), os IDs logo abaixo e a contagem total de tokens.
   - `exibir_html_notebook` renderiza o HTML inline automaticamente se o código for executado em Jupyter ou Google Colab (sem exigir `IPython` instalado ao rodar no terminal).
   - `exibir_tokens` (também exposta com o alias `show_tokens`, igual ao notebook original) exibe no terminal cada frase com os tokens delimitados por colchetes (`[peça]`), deixando espaços iniciais visíveis, seguidos dos IDs e do total de tokens.
   - `salvar_visualizacao_html` grava todas as frases coloridas no arquivo [`tokens_bpe.html`](./tokens_bpe.html), pronto para abrir em qualquer navegador.

4. **Teste com entradas desafiadoras (`executar`)**
   - Executa `exibir_tokens` sobre quatro frases planejadas para testar os limites do tokenizador:
     - `"Alice ordered a pizza."` — a mesma frase com `"pizza"` que quebrava o V1 e virava `<|unk|>` no V2;
     - `"The Jabberwocky galumphed back, chortling."` — palavras inventadas por Lewis Carroll;
     - `"antidisestablishmentarianism"` — palavra longa de 28 letras;
     - `"Wonderland 🐇 is 100% mad"` — combinação de texto, emoji multibyte UTF-8 e número com símbolo.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`tiktoken`** instalada (no Python global via `python -m pip install tiktoken`, ou no ambiente virtual `.venv` criado no **Passo 01**).

---

## Como executar

Dentro da pasta `Passo13`, execute no PowerShell:

```powershell
python passo13.py
```

Para gerar e já abrir [`tokens_bpe.html`](./tokens_bpe.html) automaticamente no navegador padrão:

```powershell
python passo13.py --abrir
```

Se preferir usar diretamente o ambiente virtual do **Passo 01**:

```powershell
..\Passo01\.venv\Scripts\python.exe passo13.py
```

### Saída esperada

```text
tamanho do vocabulário: 50,257

texto  : Alice ordered a pizza.
tokens : [Alice][ ordered][ a][ pizza][.]
ids    : 44484 6149 257 14256 13  -> 5 tokens

texto  : The Jabberwocky galumphed back, chortling.
tokens : [The][ Jab][ber][w][ock][y][ gal][ump][hed][ back][,][ ch][ort][ling][.]
ids    : 464 24404 527 86 735 88 9426 931 704 736 11 442 419 1359 13  -> 15 tokens

texto  : antidisestablishmentarianism
tokens : [ant][idis][establishment][arian][ism]
ids    : 415 29207 44390 3699 1042  -> 5 tokens

texto  : Wonderland 🐇 is 100% mad
tokens : [Wonder][land][ �][�][�][ is][ 100][%][ mad]
ids    : 42337 1044 12520 238 229 318 1802 4 8805  -> 9 tokens

🎨 Visualização colorida salva em: C:\Repo2026\MeuPriLLM\Passo13\tokens_bpe.html
```

> **O que observar na saída:**
> - **`pizza` virou um token de verdade (`14256`):** nada de `KeyError` nem `<|unk|>`; além disso, note o espaço incluído no início dos tokens (`[ ordered]`, `[ a]`, `[ pizza]`).
> - **Palavras inventadas e gigantes são fatiadas sem travar:** `Jabberwocky` vira `[ Jab][ber][w][ock][y]`, `galumphed` vira `[ gal][ump][hed]` e `antidisestablishmentarianism` (28 letras) cabe em apenas **5 subpalavras** (`[ant][idis][establishment][arian][ism]`).
> - **Por que `🐇` aparece como `[ �][�][�]`?** Em UTF-8, o emoji `🐇` ocupa 4 bytes (`\xf0\x9f\x90\x87`). O BPE do GPT-2 divide a sequência `" 🐇"` em três tokens de bytes (`12520`, `238`, `229`). Ao decodificar cada ID *isoladamente*, bytes UTF-8 incompletos aparecem como o caractere de substituição Unicode (`�`, `U+FFFD`), mas ao decodificar a lista inteira (`bpe.decode(ids)`), os bytes se juntam novamente e devolvem `"Wonderland 🐇 is 100% mad"` intacto.
>
> **Por que isso importa:** com BPE em nível de bytes, o modelo mantém um vocabulário fixo e gerenciável (`50.257` tokens) capaz de representar **qualquer** texto da internet — idiomas diferentes, erros de digitação, código, números e emojis — preservando informação em vez de jogar tudo em `<|unk|>`.

---

## Estrutura de funções

| Função | Responsabilidade |
| --- | --- |
| `carregar_tokenizador(codificacao)` | Carrega e retorna o tokenizador BPE do GPT-2 via `tiktoken.get_encoding`. |
| `tokenizar_bpe(texto, tokenizador, tokens_especiais)` | Converte o texto em lista de IDs inteiros e decodifica cada ID individualmente para expor os cortes. |
| `gerar_html_tokens(ids, pecas, paleta)` | Gera o fragmento HTML com caixas coloridas (paleta Wonderland), IDs e contagem total de tokens. |
| `exibir_html_notebook(bloco_html)` | Exibe o HTML inline quando executado em Jupyter/Colab e ignora silenciosamente no terminal. |
| `exibir_tokens(texto, tokenizador, paleta)` | Exibe os cortes, IDs e total de tokens no terminal (e no notebook, se aplicável) e retorna `(ids, pecas, bloco_html)`. Também disponível como `show_tokens`. |
| `salvar_visualizacao_html(blocos_html, caminho)` | Salva os blocos HTML em uma página standalone (`tokens_bpe.html`) para visualização no navegador. |
| `executar(abrir_navegador)` | Orquestra o carregamento do BPE, a execução nas quatro frases de exemplo, a geração do HTML e a abertura opcional no navegador (`--abrir`). |
