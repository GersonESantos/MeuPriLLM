# Passo 08 — Dividindo Texto em Tokens com Expressões Regulares

Nos **Passos 05 a 07**, vimos os limites do modelo de bigrama e usamos uma tokenização bem simples que descartava toda a pontuação. A partir deste passo, começamos a construir um **tokenizador** de verdade para o nosso LLM — começando por quebrar uma frase em **tokens** (palavras e sinais de pontuação) com expressões regulares (`re.split`).

A ideia central é evoluir em **três tentativas progressivas**, usando grupos de captura com parênteses `(...)` em `re.split(padrao, texto)` para **manter os separadores na saída** em vez de jogá-los fora.

---

## O que o script faz

O arquivo [`passo08.py`](./passo08.py) aplica três estratégias de divisão à frase `"Curiouser and curiouser! -- said Alice, who was much surprised."`:

1. **Tentativa 1 — Divisão apenas por espaços (`dividir_por_espacos`)**
   - Aplica `re.split(r"(\s)", texto)`, onde `\s` casa com qualquer caractere de espaço em branco.
   - Como o padrão está entre parênteses, os próprios espaços (`' '`) permanecem na lista, e sinais de pontuação continuam colados às palavras (`'curiouser!'`, `'Alice,'`).

2. **Tentativa 2 — Espaços, vírgulas e pontos (`dividir_espacos_virgula_ponto`)**
   - Usa o padrão `r"([,.]|\s)"` (`[,.]` significa vírgula **ou** ponto) e filtra entradas vazias ou contendo apenas espaços com `if t.strip()`.
   - Vírgulas e pontos passam a aparecer como tokens próprios, mas outros sinais — como `!` em `'curiouser!'` — ainda ficam grudados às palavras.

3. **Tentativa 3 — Pontuação completa (`tokenizar` e `PADRAO_SEPARACAO`)**
   - Aplica o padrão completo `r'([,.:;?_!"()\']|--|\s)'`, que será mantido nos próximos passos:
     - `[,.:;?_!"()\']` — qualquer um desses sinais de pontuação;
     - `|--` — ou um travessão duplo (`--`);
     - `|\s` — ou qualquer espaço em branco.
   - Usa `.strip()` para limpar espaços extras e descartar pedaços vazios, preservando cada palavra e cada sinal de pontuação como um token individual.

4. **Comparação das saídas (`executar`)**
   - Exibe os 12 primeiros itens das duas primeiras tentativas e a lista completa da terceira tentativa, retornando os tokens finais.

---

## Pré-requisitos

- **Python 3.8+** (usa apenas a biblioteca padrão do Python — não requer `pip install`).

---

## Como executar

Dentro da pasta `Passo08`, execute:

```powershell
python passo08.py
```

### Saída esperada

```text
split por espaços:      ['Curiouser', ' ', 'and', ' ', 'curiouser!', ' ', '--', ' ', 'said', ' ', 'Alice,', ' ']
...com , e .:           ['Curiouser', 'and', 'curiouser!', '--', 'said', 'Alice', ',', 'who', 'was', 'much', 'surprised', '.']
pontuação completa:     ['Curiouser', 'and', 'curiouser', '!', '--', 'said', 'Alice', ',', 'who', 'was', 'much', 'surprised', '.']
```

> **O que observar na saída:** na primeira tentativa, os espaços poluem a lista e a pontuação permanece presa às palavras (`'curiouser!'`, `'Alice,'`). Na segunda, os espaços somem e `,` e `.` se separam, mas `'curiouser!'` ainda fica junto com `!`. Na terceira tentativa, cada palavra e cada sinal de pontuação (`'!'`, `'--'`, `','`, `'.'`) vira um token limpo e independente — preservando a estrutura, as pausas e os diálogos do texto, ao contrário dos Passos 05–07 que descartavam a pontuação.

---

## Estrutura de funções

| Função | Responsabilidade |
| --- | --- |
| `dividir_por_espacos(texto)` | Tentativa 1: divide o texto apenas em espaços em branco (`\s`), mantendo os separadores na lista. |
| `dividir_espacos_virgula_ponto(texto)` | Tentativa 2: separa espaços, vírgulas e pontos (`[,.]`) e remove entradas vazias ou só com espaços. |
| `tokenizar(texto, padrao)` | Tentativa 3: separa palavras, pontuação completa e travessão duplo (`PADRAO_SEPARACAO`), descartando espaços vazios. |
| `executar()` | Executa as três tentativas sobre `FRASE_EXEMPLO`, imprime o comparativo e retorna a lista final de tokens. |
