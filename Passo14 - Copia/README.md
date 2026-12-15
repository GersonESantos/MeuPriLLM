# Passo 14 — Três Pontos Cegos Famosos do Tokenizador BPE

No **Passo 13**, carregamos o tokenizador BPE (*Byte Pair Encoding*) real do GPT-2 via **`tiktoken`** e vimos como ele resolve o problema das palavras desconhecidas (`<|unk|>`) fatiando qualquer entrada em subpalavras e bytes conhecidos. Neste passo, viramos a moeda para o outro lado: investigamos **três pontos cegos famosos do próprio tokenizador** — limitações reais que aparecem todos os dias em modelos de produção.

A ideia central combina três comportamentos inesperados do BPE:

- **Subpalavras escondem letras individuais (`"strawberry"`):** o modelo não recebe caracteres isolados, mas blocos inteiros (`[st][raw][berry]`). Contar quantas vezes a letra `r` aparece exige inferir a ortografia interna de cada token.
- **Espaços em branco fazem parte do token (`"  double  spaces"`):** o BPE incorpora espaços aos tokens e trata espaços extras como tokens próprios (`[ ]`, ID `220`), o que altera completamente os IDs dependendo de indentação ou espaçamento.
- **Números são fatiados de forma inconsistente (`"1234567890"`):** em vez de dígito a dígito ou em grupos fixos (como milhares), o BPE corta números conforme a frequência estatística no treinamento (`[123][45][678][90]`), dificultando aritmética e manipulação posicional de algarismos.

---

## O que o script faz

O arquivo [`passo14.py`](./passo14.py) reaproveita a infraestrutura do **Passo 13** e executa quatro etapas principais:

1. **Carregamento do tokenizador BPE do GPT-2 (`carregar_tokenizador`)**
   - Chama `tiktoken.get_encoding("gpt2")` para obter o tokenizador real de `50.257` tokens.

2. **Codificação e corte individual por token (`tokenizar_bpe`)**
   - Codifica cada string de teste em IDs inteiros (`tokenizador.encode`) e decodifica cada ID separadamente (`[tokenizador.decode([i]) for i in ids]`) para revelar exatamente onde o BPE cortou a entrada.

3. **Visualização no terminal e em HTML (`gerar_html_tokens`, `exibir_html_notebook`, `exibir_tokens` e `salvar_visualizacao_html`)**
   - `gerar_html_tokens` monta caixas coloridas na paleta do País das Maravilhas (`PALETA`), com a nota explicativa acima, os IDs logo abaixo e a contagem total de tokens.
   - `exibir_html_notebook` renderiza o HTML inline automaticamente se o código for executado em Jupyter ou Google Colab (sem exigir `IPython` ao rodar no terminal).
   - `exibir_tokens` imprime a explicação, a string entre aspas (`repr`, para deixar espaços iniciais explícitos), os tokens entre colchetes (`[peça]`) e os respectivos IDs.
   - `salvar_visualizacao_html` grava os três casos e a conclusão em [`pontos_cegos_bpe.html`](./pontos_cegos_bpe.html), pronto para abrir no navegador.

4. **Demonstração dos três pontos cegos (`executar`)**
   - Executa `exibir_tokens` sobre os três exemplos clássicos definidos em `PONTOS_CEGOS`:
     - `"strawberry"` — 3 tokens, e nenhum deles é uma letra isolada;
     - `"  double  spaces"` — espaços em branco fazem parte do próprio token;
     - `"1234567890"` — números são fatiados em pontos estranhos e inconsistentes.
   - Imprime a conclusão de que muitos enigmas do tipo *"a IA não consegue fazer X"* são, na prática, consequência direta de como o tokenizador enxerga o texto.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`tiktoken`** instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo14`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo14.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo14.py
```

Após a execução, abra [`pontos_cegos_bpe.html`](./pontos_cegos_bpe.html) no navegador para ver as caixas coloridas equivalentes à saída HTML do notebook.

### Saída esperada

```text
# 3 tokens, e nenhum deles é uma letra isolada
texto  : 'strawberry'
tokens : [st][raw][berry]
ids    : 301 1831 8396  -> 3 tokens

# espaços em branco fazem parte do próprio token
texto  : '  double  spaces'
tokens : [ ][ double][ ][ spaces]
ids    : 220 4274 220 9029  -> 4 tokens

# números são fatiados em pontos estranhos e inconsistentes
texto  : '1234567890'
tokens : [123][45][678][90]
ids    : 10163 2231 30924 3829  -> 4 tokens

💡 Um modelo que enxerga 'st | raw | berry' precisa se esforçar surpreendentemente
   para contar a letra r. Muitos enigmas de 'a IA não consegue fazer X' são enigmas do tokenizador.

🎨 Visualização colorida salva em: C:\Repo2026\MeuPriLLM\Passo14\pontos_cegos_bpe.html
```

> **O que observar na saída:**
> - **O caso clássico do `"strawberry"` (`[st][raw][berry]`):** a palavra inteira vira apenas 3 IDs (`301`, `1831`, `8396`). O modelo nunca recebe as 10 letras separadas — ele vê um bloco `"st"`, um bloco `"raw"` e um bloco `"berry"`, tendo de reconstruir mentalmente que há um `r` em `raw` e dois `r`s em `berry`.
> - **O caso do `"  double  spaces"` (`[ ][ double][ ][ spaces]`):** o primeiro espaço vira um token isolado (`220`), o segundo espaço fica colado à palavra `[ double]` (`4274`), o terceiro vira novamente `220` e o quarto se junta a `[ spaces]` (`9029`). É por isso que espaços extras em prompts, tabelas alinhadas ou código indentado alteram tanto a sequência de tokens.
> - **O caso do `"1234567890"` (`[123][45][678][90]`):** a sequência de 10 dígitos é dividida em blocos irregulares de 3, 2, 3 e 2 algarismos (`10163`, `2231`, `30924`, `3829`), sem respeitar unidades, dezenas ou centenas.
>
> **Por que isso importa:** antes de atribuir uma falha de um LLM à "falta de inteligência", vale inspecionar o que o tokenizador realmente entregou à rede neural. Tarefas como contar letras, inverter palavras, alinhar espaços ou fazer contas com números longos ficam artificialmente difíceis porque o modelo opera sobre **tokens estatísticos**, e não sobre caracteres ou dígitos individuais.

---

## Estrutura de funções

| Função | Responsabilidade |
| --- | --- |
| `carregar_tokenizador(codificacao)` | Carrega e retorna o tokenizador BPE do GPT-2 via `tiktoken.get_encoding`. |
| `tokenizar_bpe(texto, tokenizador, tokens_especiais)` | Converte o texto em lista de IDs inteiros e decodifica cada ID individualmente para expor os cortes. |
| `gerar_html_tokens(ids, pecas, paleta, comentario)` | Gera o fragmento HTML com nota opcional, caixas coloridas (paleta Wonderland), IDs e contagem total de tokens. |
| `exibir_html_notebook(bloco_html)` | Exibe o HTML inline quando executado em Jupyter/Colab e ignora silenciosamente no terminal. |
| `exibir_tokens(texto, tokenizador, paleta, comentario)` | Exibe a nota, o texto original (`repr`), os cortes, IDs e total de tokens no terminal (e no notebook, se aplicável). |
| `salvar_visualizacao_html(blocos_html, caminho)` | Salva os blocos HTML e a nota final em uma página standalone (`pontos_cegos_bpe.html`) para visualização no navegador. |
| `executar()` | Orquestra o carregamento do BPE, a demonstração dos três pontos cegos e a geração do arquivo HTML. |

