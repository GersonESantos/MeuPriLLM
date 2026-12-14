# Passo 09 — Construindo o Vocabulário Completo do Livro

No **Passo 08**, desenvolvemos a expressão regular `PADRAO_SEPARACAO` para dividir uma frase em palavras e sinais de pontuação sem descartá-los. Neste passo, aplicamos esse mesmo separador ao **livro inteiro** de *Alice's Adventures in Wonderland* e construímos o **vocabulário** do nosso tokenizador.

A ideia central é mapear cada **token único** para um **ID inteiro** (`token -> id`), ordenando todos os tokens distintos em ordem alfabética com `sorted(set(...))` — passo fundamental para transformar texto em números que uma rede neural consegue processar.

---

## O que o script faz

O arquivo [`passo09.py`](./passo09.py) executa cinco etapas principais:

1. **Carregamento e limpeza do texto (`carregar_alice`)**
   - Procura `alice.txt` na pasta atual (`Passo09`) e, se não encontrar, reaproveita automaticamente o arquivo em cache de `../Passo08/alice.txt` até `../Passo04/alice.txt`.
   - Caso não exista em nenhum desses locais, baixa o livro diretamente do Projeto Gutenberg (usando certificados nativos do sistema operacional via `truststore`, quando disponível) e salva em cache.
   - Remove cabeçalhos, rodapés, avisos legais e sumário com `limpar_gutenberg`.

2. **Tokenização do livro inteiro (`tokenizar`)**
   - Aplica o padrão completo `PADRAO_SEPARACAO` (`r'([,.:;?_!"()\']|--|\s)'`), definido no Passo 08, sobre toda a string `alice`.
   - Usa `.strip()` para limpar espaços extras e descartar pedaços vazios, mantendo palavras, travessões duplos (`--`) e sinais de pontuação como tokens independentes.

3. **Construção do vocabulário (`construir_vocabulario`)**
   - Extrai os tokens distintos em ordem alfabética com `sorted(set(tokens))`.
   - Cria o dicionário `{token: idx for idx, token in enumerate(palavras_unicas)}`, atribuindo um ID inteiro sequencial (`0`, `1`, `2`, ...) a cada token único.

4. **Inspeção do vocabulário (`exibir_amostra_vocabulario`)**
   - Exibe uma fatia do meio do vocabulário (índices `1200` a `1209`), usando `{token!r}` para mostrar as aspas e deixar visíveis eventuais espaços ou sinais de pontuação.

5. **Execução e resumo (`executar`)**
   - Imprime o total de tokens no livro, o tamanho do vocabulário (tokens únicos), exibe a amostra do vocabulário e retorna a tupla `(tokens, vocabulario)`.

---

## Pré-requisitos

- **Python 3.8+** (usa apenas a biblioteca padrão do Python — não requer `pip install`).

---

## Como executar

Dentro da pasta `Passo09`, execute:

```powershell
python passo09.py
```

### Saída esperada

```text
32,642 tokens no livro
3,342 tokens únicos -> esse é o tamanho do nosso vocabulário

Algumas entradas do meio do vocabulário:
   1200  'footmen'
   1201  'footsteps'
   1202  'for'
   1203  'forehead'
   1204  'forepaws'
   1205  'forget'
   1206  'forgetting'
   1207  'forgot'
   1208  'forgotten'
   1209  'fork'
```

> **O que observar na saída:** o livro inteiro gera **32.642 tokens** — mais do que nos Passos 05–07, porque agora cada sinal de pontuação também conta como token. Desses, existem **3.342 tokens únicos** (IDs de `0` a `3341`), que formam o tamanho do nosso vocabulário. Como ainda não convertemos tudo para minúsculas nem usamos subpalavras, variações como `'forget'`, `'forgetting'`, `'forgot'` e `'forgotten'` recebem IDs distintos e consecutivos na ordenação alfabética. Esse dicionário `token -> id` é a base para codificar texto em números e decodificar de volta nos próximos passos.

---

## Estrutura de funções

| Função | Responsabilidade |
| --- | --- |
| `criar_contexto_ssl()` | Cria contexto TLS usando os certificados nativos do SO (`truststore`) com fallback padrão. |
| `baixar_livro(url, caminho)` | Baixa o arquivo do livro uma única vez e guarda em disco. |
| `limpar_gutenberg(texto_bruto)` | Remove avisos legais, cabeçalho, rodapé e sumário do Projeto Gutenberg. |
| `carregar_alice(diretorio)` | Localiza (ou baixa) `alice.txt` e devolve o texto limpo. |
| `tokenizar(texto, padrao)` | Aplica `PADRAO_SEPARACAO` ao texto, preservando pontuação e removendo espaços vazios. |
| `construir_vocabulario(tokens)` | Remove duplicatas, ordena os tokens alfabeticamente e devolve o dicionário `{token: id}`. |
| `exibir_amostra_vocabulario(vocabulario, inicio, fim)` | Exibe um recorte do vocabulário mostrando cada ID inteiro e o respectivo token com `!r`. |
| `executar()` | Orquestra carregamento, tokenização, construção do vocabulário, exibição das estatísticas e retorno dos resultados. |
