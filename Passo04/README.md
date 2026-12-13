# Passo 04 — Download e Limpeza dos Textos de Treino

Neste passo preparamos os dados textuais que serão usados para treinar nosso modelo de linguagem. O script [`Passo04.py`](Passo04.py) baixa dois livros de domínio público do **Projeto Gutenberg**, remove trechos que não fazem parte da narrativa e deixa o texto limpo pronto para os próximos passos.

## Livros utilizados

| Chave | Obra | Arquivo em cache | Caracteres (limpos) |
| --- | --- | --- | ---: |
| `alice` | *Alice's Adventures in Wonderland* (Lewis Carroll) | `alice.txt` | 144.065 |
| `sherlock` | *The Adventures of Sherlock Holmes* (Arthur Conan Doyle) | `sherlock.txt` | 561.660 |

## O que o script faz

1. **Download com cache local (`baixar_livro`)**: baixa `alice.txt` e `sherlock.txt` apenas na primeira execução e grava no disco somente após concluir a leitura. Nas execuções seguintes, reutiliza os arquivos já salvos na pasta `Passo04`.
2. **Validação HTTPS compatível com Windows (`criar_contexto_ssl`)**: utiliza `truststore` (ou `pip._vendor.truststore`, já embutido no `pip` recente) para validar certificados TLS usando o repositório nativo do sistema operacional, evitando erros de SSL em redes com proxy ou antivírus sem desativar a verificação de segurança.
3. **Limpeza do texto (`limpar_gutenberg`)**:
   - Recorta apenas o conteúdo entre os marcadores `*** START OF ... ***` e `*** END OF ... ***` do Projeto Gutenberg, descartando cabeçalhos e avisos legais.
   - Padroniza quebras de linha (`\r\n` → `\n`) e reduz sequências de linhas em branco consecutivas.
   - Remove linhas de sumário com numeração romana recuada (ex.: `CHAPTER I. Título`).
4. **Carregamento e inspeção (`carregar_textos`)**: lê os arquivos com `utf-8-sig` (tratando eventual BOM UTF-8), exibe o total de caracteres de cada obra, mostra os primeiros 350 caracteres de `alice` e retorna o dicionário `textos` para uso em outros módulos.

## Pré-requisitos

- **Python 3.10+** (utiliza apenas módulos da biblioteca padrão: `os`, `re`, `ssl` e `urllib.request`).

## Como executar

No terminal (com sua `.venv` ativada, dentro da pasta `Passo04`):

```powershell
python Passo04.py
```

## Saída esperada

Na primeira execução (baixando os arquivos):

```text
baixado -> C:\Repo2026\MeuPriLLM\Passo04\alice.txt
alice     144,065 caracteres
baixado -> C:\Repo2026\MeuPriLLM\Passo04\sherlock.txt
sherlock  561,660 caracteres

--- primeiros 350 caracteres do nosso texto de treino ---

[Illustration]

Alice’s Adventures in Wonderland

by Lewis Carroll

THE MILLENNIUM FULCRUM EDITION 3.0

Contents

CHAPTER I.
Down the Rabbit-Hole

Alice was beginning to get very tired of sitting by her sister on the
bank, and of having nothing to do: once or twice she had peeped into
the book her sister was reading, but it had no pictures or
conve
```

Nas execuções seguintes, as linhas `baixado -> ...` não aparecem porque os arquivos já estão em cache local.

## Conceitos trabalhados

- **Cache em disco**: evita downloads repetidos e acelera o desenvolvimento.
- **Expressões regulares (`re`)**: uso de `re.S` (`DOTALL`) para casar padrões em múltiplas linhas e `re.M` (`MULTILINE`) para filtrar linhas específicas.
- **Codificação `utf-8-sig`**: leitura segura de arquivos UTF-8 que contenham marcador de ordem de bytes (BOM).
- **Fatiamento (*slicing*) de strings**: `alice[:350]` para inspecionar uma amostra inicial do corpus.
- **Formatação de strings**: alinhamento e separador de milhar com f-strings (`{nome:<9}` e `{len(...):>7,}`).
