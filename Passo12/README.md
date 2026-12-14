# Passo 12 — Tokens Especiais (`<|endoftext|>`, `<|unk|>`) e `SimpleTokenizerV2`

No **Passo 11**, quebramos o **`SimpleTokenizerV1`** deliberadamente com uma palavra fora do vocabulário (`"pizza"`) para expor o erro **`KeyError`**. Neste passo, resolvemos o travamento adicionando **dois tokens especiais** ao final do vocabulário e criando a classe **`SimpleTokenizerV2`**.

A ideia central combina dois conceitos:

- **Tokens especiais no vocabulário:**
  - `<|endoftext|>` — marca a fronteira entre dois textos ou documentos independentes (como os modelos GPT fazem no treinamento);
  - `<|unk|>` — representa qualquer token desconhecido (*unknown*) que não esteja no vocabulário do livro.
- **Herança em Python (`class SimpleTokenizerV2(SimpleTokenizerV1)`):** a nova classe herda `__init__` e `decode` diretamente de `SimpleTokenizerV1` e sobrescreve apenas o método `encode()`, acrescentando uma única linha para trocar palavras ausentes por `<|unk|>` em vez de levantar `KeyError`.

---

## O que o script faz

O arquivo [`passo12.py`](./passo12.py) executa quatro etapas principais:

1. **Carregamento e limpeza do texto (`carregar_alice`)**
   - Procura `alice.txt` na pasta atual (`Passo12`) e, se não encontrar, reaproveita automaticamente o arquivo em cache de `../Passo11/alice.txt` até `../Passo04/alice.txt`.
   - Caso não exista em nenhum desses locais, baixa o livro diretamente do Projeto Gutenberg (usando certificados nativos do sistema operacional via `truststore`, quando disponível) e salva em cache.
   - Remove cabeçalhos, rodapés, avisos legais e sumário com `limpar_gutenberg`.

2. **Tokenização e vocabulário V2 (`tokenizar` e `construir_vocabulario`)**
   - Reaproveita o padrão `PADRAO_SEPARACAO` (`r'([,.:;?_!"()\']|--|\s)'`) do Passo 08 para tokenizar todo o livro.
   - Monta o vocabulário ordenado em ordem alfabética e acrescenta `TOKENS_ESPECIAIS = ["<|endoftext|>", "<|unk|>"]` ao **final** da lista, atribuindo a eles os dois últimos IDs (`3342` e `3343`) sem alterar os IDs das palavras originais.

3. **Criação do `SimpleTokenizerV2` por herança**
   - Mantém `SimpleTokenizerV1` intacta e define `class SimpleTokenizerV2(SimpleTokenizerV1)`.
   - Sobrescreve somente `encode(self, texto)`: após dividir o texto com `tokenizar(texto)`, substitui qualquer token ausente em `self.str_to_int` por `"<|unk|>"` antes de convertê-lo para seu ID inteiro.
   - Herda `decode(self, ids)` sem precisar duplicar código.

4. **Teste de codificação e decodificação (`executar`)**
   - Instancia `SimpleTokenizerV2(vocabulario_v2)`, codifica a frase `"Alice ordered a pizza <|endoftext|> The Cheshire Cat approved."`, decodifica os IDs gerados de volta para texto, exibe a limitação do uso de `<|unk|>` e retorna `(tokenizador_v2, ids, decodificado)`.

---

## Pré-requisitos

- **Python 3.8+** (usa apenas a biblioteca padrão do Python — não requer `pip install`).

---

## Como executar

Dentro da pasta `Passo12`, execute:

```powershell
python passo12.py
```

### Saída esperada

```text
entrada: Alice ordered a pizza <|endoftext|> The Cheshire Cat approved.
ids    : [19, 1885, 365, 3343, 3342, 303, 56, 50, 3343, 5]
saída  : Alice ordered a <|unk|> <|endoftext|> The Cheshire Cat <|unk|>.

😬 Toda palavra fora do País das Maravilhas vira a mesma massa <|unk|>.
   O modelo nunca consegue aprender nada sobre elas. Precisamos de algo mais esperto.
```

> **O que observar na saída:** o tokenizador não quebra mais com `KeyError`. O marcador `<|endoftext|>` é reconhecido normalmente com o ID `3342`, enquanto as duas palavras fora de *Alice's Adventures in Wonderland* (`'pizza'` e `'approved'`) são mapeadas para o **mesmo** ID `3343` (`<|unk|>`).  
> **Por que isso importa:** trocar palavras desconhecidas por `<|unk|>` evita travamentos, mas destrói informação — para o modelo, `"pizza"` e `"approved"` passam a ser idênticas. Para lidar com qualquer palavra sem perder significado nem explodir o tamanho do vocabulário, os LLMs modernos usam tokenização por subpalavras (**BPE — Byte Pair Encoding**), que veremos nos próximos passos.

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `criar_contexto_ssl()` | Cria contexto TLS usando os certificados nativos do SO (`truststore`) com fallback padrão. |
| `baixar_livro(url, caminho)` | Baixa o arquivo do livro uma única vez e guarda em disco. |
| `limpar_gutenberg(texto_bruto)` | Remove avisos legais, cabeçalho, rodapé e sumário do Projeto Gutenberg. |
| `carregar_alice(diretorio)` | Localiza (ou baixa) `alice.txt` e devolve o texto limpo. |
| `tokenizar(texto, padrao)` | Aplica `PADRAO_SEPARACAO` ao texto, preservando pontuação e removendo espaços vazios. |
| `construir_vocabulario(tokens, tokens_especiais)` | Remove duplicatas, ordena os tokens alfabeticamente, acrescenta os tokens especiais ao final e devolve `{token: id}`. |
| `SimpleTokenizerV1` | Classe base que encapsula `str_to_int` e `int_to_str` para converter texto ↔ IDs. |
| `SimpleTokenizerV1.encode(texto)` | Tokeniza o texto e retorna a lista de IDs inteiros correspondentes (levanta `KeyError` para tokens ausentes). |
| `SimpleTokenizerV1.decode(ids)` | Converte uma lista de IDs inteiros de volta em texto, ajustando espaços antes da pontuação. |
| `SimpleTokenizerV2` | Subclasse de `SimpleTokenizerV1` que trata palavras fora do vocabulário sem quebrar. |
| `SimpleTokenizerV2.encode(texto)` | Sobrescreve `encode`, trocando tokens ausentes no vocabulário por `"<|unk|>"` antes de mapear para IDs. |
| `executar()` | Orquestra carregamento, construção do vocabulário V2, instância de `SimpleTokenizerV2` e demonstração com tokens especiais. |
