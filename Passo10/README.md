# Passo 10 — Tokenizador Simples com `encode` e `decode` (`SimpleTokenizerV1`)

No **Passo 08**, definimos a expressão regular `PADRAO_SEPARACAO` para dividir texto em palavras e sinais de pontuação. No **Passo 09**, aplicamos esse padrão ao livro inteiro de *Alice's Adventures in Wonderland* e construímos o vocabulário (`token -> id`). Neste passo, empacotamos esse vocabulário na classe **`SimpleTokenizerV1`**, que traduz texto em números e números de volta em texto.

A ideia central é reunir em uma única `class` as **duas tabelas de consulta** (`str_to_int` e `int_to_str`) e os **dois métodos** que operam sobre elas:

- `encode(texto)` → lista de IDs inteiros (o que o modelo consome);
- `decode(ids)` → string de texto (o que nós lemos de volta).

---

## O que o script faz

O arquivo [`passo10.py`](./passo10.py) executa quatro etapas principais:

1. **Carregamento e limpeza do texto (`carregar_alice`)**
   - Procura `alice.txt` na pasta atual (`Passo10`) e, se não encontrar, reaproveita automaticamente o arquivo em cache de `../Passo09/alice.txt` até `../Passo04/alice.txt`.
   - Caso não exista em nenhum desses locais, baixa o livro diretamente do Projeto Gutenberg (usando certificados nativos do sistema operacional via `truststore`, quando disponível) e salva em cache.
   - Remove cabeçalhos, rodapés, avisos legais e sumário com `limpar_gutenberg`.

2. **Tokenização e construção do vocabulário (`tokenizar` e `construir_vocabulario`)**
   - Reaproveita o padrão `PADRAO_SEPARACAO` (`r'([,.:;?_!"()\']|--|\s)'`) do Passo 08 para tokenizar todo o livro.
   - Monta o dicionário ordenado `vocabulario` (`token -> id`) exatamente como no Passo 09.

3. **Empacotamento na classe `SimpleTokenizerV1`**
   - `__init__(self, vocabulario)`: armazena o mapa `self.str_to_int` (`"Alice" -> 19`) e constrói o mapa reverso `self.int_to_str` (`19 -> "Alice"`).
   - `encode(self, texto)`: divide a frase com `tokenizar(texto)` e substitui cada token pelo seu ID inteiro usando `self.str_to_int[t]`.
   - `decode(self, ids)`: traduz cada ID de volta para o token correspondente com `self.int_to_str[i]`, une os tokens com espaços (`" ".join(...)`) e remove os espaços antes da pontuação com `re.sub(r'\s+([,.:;?!"()\'])', r"\1", texto)`.

4. **Teste de codificação e decodificação (`executar`)**
   - Instancia `SimpleTokenizerV1(vocabulario)`, codifica a frase `"Alice was beginning to get very tired of sitting by her sister."`, decodifica os IDs gerados de volta para texto, exibe os resultados e retorna `(tokenizador, ids, decodificado)`.

---

## Pré-requisitos

- **Python 3.8+** (usa apenas a biblioteca padrão do Python — não requer `pip install`).

---

## Como executar

Dentro da pasta `Passo10`, execute:

```powershell
python passo10.py
```

### Saída esperada

```text
codificado: [19, 2837, 551, 2667, 1255, 2808, 2665, 1855, 2373, 652, 1376, 2367, 5]
decodificado: Alice was beginning to get very tired of sitting by her sister.
```

> **O que observar na saída:** a frase de 12 palavras e 1 ponto final vira uma lista de **13 IDs inteiros** — começando por `19` (`'Alice'`) e terminando em `5` (`'.'`). Na volta, `decode` reconstrói exatamente a frase original, removendo o espaço extra antes do ponto final (`sister.` em vez de `sister .`) graças à expressão regular `re.sub(r'\s+([,.:;?!"()\'])', r"\1", texto)`.  
> **Limitação da V1:** como `encode` faz busca direta em `self.str_to_int[t]`, qualquer palavra que não tenha aparecido em *Alice* gerará um `KeyError` — limitação que será resolvida nos próximos passos com tokens especiais e, depois, com tokenização por subpalavras (BPE).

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
| `SimpleTokenizerV1.encode(texto)` | Tokeniza o texto e retorna a lista de IDs inteiros correspondentes. |
| `SimpleTokenizerV1.decode(ids)` | Converte uma lista de IDs inteiros de volta em texto, ajustando espaços antes da pontuação. |
| `executar()` | Orquestra carregamento, construção do vocabulário, instância do tokenizador e teste de ida e volta. |
