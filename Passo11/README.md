# Passo 11 — Quebrando o `SimpleTokenizerV1` com Palavras Desconhecidas

No **Passo 10**, empacotamos o vocabulário de *Alice's Adventures in Wonderland* na classe **`SimpleTokenizerV1`**, capaz de codificar e decodificar frases compostas por palavras presentes no livro. Neste passo, quebramos o tokenizador **deliberadamente** para expor sua principal limitação: qualquer palavra fora do vocabulário (*out-of-vocabulary*, ou OOV) provoca um erro **`KeyError`**.

A ideia central é envolver a chamada `tokenizador.encode("Alice ordered a pizza")` em um bloco **`try` / `except KeyError`** para capturar a exceção de forma controlada, ler a mensagem de erro sem derrubar o programa e evidenciar por que um tokenizador baseado apenas em um vocabulário fixo de palavras não sobrevive a textos reais da internet.

---

## O que o script faz

O arquivo [`passo11.py`](./passo11.py) executa quatro etapas principais:

1. **Carregamento e limpeza do texto (`carregar_alice`)**
   - Procura `alice.txt` na pasta atual (`Passo11`) e, se não encontrar, reaproveita automaticamente o arquivo em cache de `../Passo10/alice.txt` até `../Passo04/alice.txt`.
   - Caso não exista em nenhum desses locais, baixa o livro diretamente do Projeto Gutenberg (usando certificados nativos do sistema operacional via `truststore`, quando disponível) e salva em cache.
   - Remove cabeçalhos, rodapés, avisos legais e sumário com `limpar_gutenberg`.

2. **Tokenização, vocabulário e tokenizador (`tokenizar`, `construir_vocabulario` e `SimpleTokenizerV1`)**
   - Reaproveita o padrão `PADRAO_SEPARACAO` (`r'([,.:;?_!"()\']|--|\s)'`) do Passo 08, constrói o vocabulário ordenado do Passo 09 e instancia `SimpleTokenizerV1` do Passo 10.

3. **Teste proposital de palavra desconhecida (`testar_palavra_desconhecida`)**
   - Tenta codificar a frase `FRASE_DESCONHECIDA = "Alice ordered a pizza"` com `tokenizador.encode(frase)`.
   - Usa `try` / `except KeyError as erro` para interceptar a exceção gerada quando um token não existe no dicionário `self.str_to_int`.
   - Imprime a causa do erro (`💥 KeyError: 'pizza'`) e explica por que o tokenizador falha diante de palavras inéditas, retornando a exceção capturada (ou a lista de IDs, caso todos os tokens existam no vocabulário).

4. **Execução da demonstração (`executar`)**
   - Orquestra o carregamento do livro, a construção do vocabulário, a instância de `SimpleTokenizerV1`, a chamada a `testar_palavra_desconhecida` e retorna `(tokenizador, resultado)`.

---

## Pré-requisitos

- **Python 3.8+** (usa apenas a biblioteca padrão do Python — não requer `pip install`).

---

## Como executar

Dentro da pasta `Passo11`, execute:

```powershell
python passo11.py
```

### Saída esperada

```text
💥 KeyError: 'pizza'

'pizza' não aparece em Alice no País das Maravilhas, portanto não tem um ID.
Um tokenizador que quebra diante de palavras desconhecidas não vai sobreviver à internet.
```

> **O que observar na saída:** os tokens `'Alice'`, `'ordered'` e `'a'` existem no texto de *Alice's Adventures in Wonderland* e são convertidos normalmente, mas ao chegar em `'pizza'`, a busca direta `self.str_to_int[t]` dentro de `SimpleTokenizerV1.encode` levanta `KeyError: 'pizza'`.  
> **Por que isso importa:** um vocabulário fechado no nível de palavras sempre falhará diante de termos novos, nomes próprios, gírias ou erros de digitação. Nos próximos passos, vamos contornar esse problema primeiro com tokens especiais (como `<|unk|>` e `<|endoftext|>`) e, em seguida, resolvê-lo de verdade com tokenização por subpalavras (**BPE**).

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `criar_contexto_ssl()` | Cria contexto TLS usando os certificados nativos do SO (`truststore`) com fallback padrão. |
| `baixar_livro(url, caminho)` | Baixa o arquivo do livro uma única vez e guarda em disco. |
| `limpar_gutenberg(texto_bruto)` | Remove avisos legais, cabeçalho, rodapé e sumário do Projeto Gutenberg. |
| `carregar_alice(diretorio)` | Localiza (ou baixa) `alice.txt` e devolve o texto limpo. |
| `tokenizar(texto, padrao)` | Aplica `PADRAO_SEPARACAO` ao texto, preservando pontuação e removendo espaços vazios. |
| `construir_vocabulario(tokens)` | Remove duplicatas, ordena os tokens alfabeticamente e devolve o dicionário `{token: id}`. |
| `SimpleTokenizerV1` | Classe que encapsula os dicionários `str_to_int` e `int_to_str` para converter texto ↔ IDs. |
| `SimpleTokenizerV1.encode(texto)` | Tokeniza o texto e retorna a lista de IDs inteiros correspondentes (levanta `KeyError` para tokens ausentes). |
| `SimpleTokenizerV1.decode(ids)` | Converte uma lista de IDs inteiros de volta em texto, ajustando espaços antes da pontuação. |
| `testar_palavra_desconhecida(tokenizador, frase)` | Tenta codificar uma frase contendo palavra fora do vocabulário e captura o `KeyError` com mensagem explicativa. |
| `executar()` | Orquestra carregamento, construção do vocabulário, instância do tokenizador e demonstração do `KeyError`. |
