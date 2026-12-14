# Passo 15 — Tokenizando o Livro Inteiro com BPE e o Jogo de Prever o Próximo Token

Nos **Passos 13 e 14**, carregamos o tokenizador BPE (*Byte Pair Encoding*) real do GPT-2 via **`tiktoken`**, visualizamos como ele fatia palavras difíceis em subpalavras e investigamos três pontos cegos famosos da tokenização. Neste passo, aplicamos esse mesmo tokenizador ao **livro inteiro** de *Alice's Adventures in Wonderland* e damos o primeiro passo rumo ao treinamento de um LLM: montar o jogo de **"prever o próximo token"** (*next-token prediction*).

A ideia central combina três conceitos:

- **O livro inteiro como uma sequência de inteiros:** ao passar o texto limpo de *Alice no País das Maravilhas* para `bpe.encode(alice)`, o romance completo é convertido em uma lista de **`44.345` tokens GPT-2** — a matéria-prima numérica que alimentará o modelo.
- **Recorte a partir da narrativa (`INICIO_AMOSTRA = 50`):** pulamos os 50 primeiros tokens (página de título e cabeçalho) para começar diretamente no início da história (*"Alice was beginning to..."*).
- **Pares progressivos `(contexto -> próximo token)`:** com `TAMANHO_CONTEXTO = 4`, construímos quatro exemplos passo a passo em que o modelo recebe os primeiros `i` tokens (`amostra_ids[:i]`) como entrada e tem como alvo o token imediatamente seguinte (`amostra_ids[i]`). Esse é exatamente o objetivo de aprendizado por trás de modelos autorregressivos como o GPT.

---

## O que o script faz

O arquivo [`passo15.py`](./passo15.py) combina o carregamento de *Alice* dos passos anteriores com o tokenizador BPE do GPT-2 e executa quatro etapas principais:

1. **Carregamento e limpeza do texto (`carregar_alice`)**
   - Procura `alice.txt` na pasta atual (`Passo15`) e, se não encontrar, reaproveita automaticamente o arquivo em cache de `../Passo14/alice.txt` até `../Passo04/alice.txt`.
   - Caso não exista em nenhum desses locais, baixa o livro diretamente do Projeto Gutenberg (usando certificados nativos do sistema operacional via `truststore`, quando disponível) e salva em cache.
   - Remove cabeçalhos, rodapés, avisos legais e sumário com `limpar_gutenberg`.

2. **Tokenização BPE do livro inteiro (`carregar_tokenizador` e `bpe.encode`)**
   - Carrega o tokenizador oficial do GPT-2 com `tiktoken.get_encoding("gpt2")`.
   - Codifica o romance inteiro em uma lista de IDs inteiros (`tokens_livro`) e exibe a contagem total de tokens GPT-2.

3. **Geração dos pares de contexto e alvo (`gerar_pares_proximo_token`)**
   - Fatia a sequência a partir do índice `INICIO_AMOSTRA = 50` (`tokens_livro[50:]`) para pular a página de título.
   - Percorre `i` de `1` até `TAMANHO_CONTEXTO` (`4`) e monta os pares `(contexto, alvo)` onde `contexto = ids_amostra[:i]` e `alvo = ids_amostra[i]`.

4. **Exibição do jogo de prever o próximo token (`exibir_jogo_proximo_token` e `executar`)**
   - Decodifica cada contexto e seu respectivo alvo com `bpe.decode(...)` usando `repr` (`!r`) para deixar explícitos quebras de linha (`'\n'`) e espaços iniciais embutidos nos tokens (`' was'`, `' beginning'`, `' to'`).
   - Imprime cada transição no formato `contexto ---> próximo_token` e retorna `(bpe, tokens_livro, amostra_ids, pares)`.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`tiktoken`** instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo15`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo15.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo15.py
```

### Saída esperada

```text
Alice no País das Maravilhas = 44,345 tokens GPT-2

'\n'                                          ---> 'Alice'
'\nAlice'                                     ---> ' was'
'\nAlice was'                                 ---> ' beginning'
'\nAlice was beginning'                       ---> ' to'
```

> **O que observar na saída:**
> - **O livro inteiro vira `44.345` tokens GPT-2:** com um vocabulário de subpalavras de `50.257` entradas, todo o texto limpo de *Alice's Adventures in Wonderland* se resume a uma sequência contínua de inteiros pronta para ser fatiada em exemplos de treinamento.
> - **Cada linha representa uma tarefa de previsão:** a partir de `'\n'`, o alvo é `'Alice'`; a partir de `'\nAlice'`, o alvo é `' was'`; a partir de `'\nAlice was'`, o alvo é `' beginning'`; e a partir de `'\nAlice was beginning'`, o alvo é `' to'`.
> - **Espaços e quebras de linha são tokens reais:** graças ao uso de `!r` (`repr`), fica visível tanto a quebra de linha inicial (`'\n'`) quanto o espaço embutido antes de cada palavra seguinte (`' was'`, `' beginning'`, `' to'`), exatamente como vimos nos **Passos 13 e 14**.
>
> **Por que isso importa:** treinar um LLM não requer rótulos manuais feitos por humanos — o próprio texto fornece supervisão gratuita (*self-supervised learning*), onde cada posição da sequência serve de alvo para os tokens anteriores. Nos próximos passos, vamos transformar essa ideia em **janelas deslizantes** (*sliding windows*) organizadas em *batches* do PyTorch (`Dataset` e `DataLoader`) para alimentar a rede neural em escala.

---

## Estrutura de funções

| Função | Responsabilidade |
| --- | --- |
| `criar_contexto_ssl()` | Cria contexto TLS usando os certificados nativos do SO (`truststore`) com fallback padrão. |
| `baixar_livro(url, caminho)` | Baixa o arquivo do livro uma única vez e guarda em disco. |
| `limpar_gutenberg(texto_bruto)` | Remove avisos legais, cabeçalho, rodapé e sumário do Projeto Gutenberg. |
| `carregar_alice(diretorio)` | Localiza (ou baixa) `alice.txt` reaproveitando passos anteriores e devolve o texto limpo. |
| `carregar_tokenizador(codificacao)` | Carrega e retorna o tokenizador BPE do GPT-2 via `tiktoken.get_encoding`. |
| `gerar_pares_proximo_token(ids_amostra, tamanho_contexto)` | Constrói a lista de pares `(contexto, alvo)` para `i` de `1` até `tamanho_contexto`. |
| `exibir_jogo_proximo_token(pares, tokenizador)` | Decodifica e imprime cada transição `contexto ---> próximo_token` usando `repr`. |
| `executar()` | Orquestra carregamento do livro, tokenização BPE, geração dos pares e exibição do jogo do próximo token. |
