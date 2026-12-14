# Passo 05 — Treinamento do Modelo de Bigrama

Este passo constrói e "treina" o nosso primeiro modelo de linguagem estatístico: um **modelo de bigrama** baseado no texto de *Alice's Adventures in Wonderland* (Projeto Gutenberg).

A ideia central é simples: para cada palavra do livro, contamos **quais palavras aparecem imediatamente depois dela** e com que frequência. Todo o modelo cabe em um único dicionário de contadores (`defaultdict(Counter)`).

---

## O que o script faz

O arquivo [`passo05.py`](./passo05.py) executa quatro etapas principais:

1. **Carregamento e limpeza do texto (`carregar_alice`)**
   - Procura `alice.txt` na pasta atual (`Passo05`).
   - Se não encontrar, reaproveita automaticamente o arquivo já baixado em `../Passo04/alice.txt`.
   - Caso não exista em nenhum dos dois locais, faz o download direto do Projeto Gutenberg (usando certificados nativos do sistema operacional via `truststore`, quando disponível) e salva em cache.
   - Remove cabeçalhos, rodapés, avisos legais e sumário com `limpar_gutenberg`.

2. **Tokenização em palavras (`tokenizar_palavras`)**
   - Converte o texto para minúsculas e extrai sequências de letras e apóstrofos com a expressão regular `r"[a-zA-Z']+"`, descartando pontuação.

3. **Treinamento do bigrama (`treinar_bigrama`)**
   - Percorre pares consecutivos `(palavra_atual, proxima_palavra)` usando `zip(palavras, palavras[1:])`.
   - Incrementa `seguintes[palavra_atual][proxima_palavra] += 1`.

4. **Inspeção do modelo (`inspecionar_modelo`)**
   - Exibe as 5 palavras mais frequentes que aparecem logo após `"alice"`, `"queen"`, `"very"` e `"tea"`.

---

## Pré-requisitos

- **Python 3.8+** (usa apenas a biblioteca padrão do Python — não requer `pip install`).

---

## Como executar

Dentro da pasta `Passo05`, execute:

```powershell
python passo05.py
```

### Saída esperada

```text
27,350 palavras em Alice no País das Maravilhas

depois de 'alice':  and (20), was (17), i (16), s (12), thought (12)
depois de 'queen':  and (7), s (7), said (5), of (4), was (4)
depois de 'very':  much (10), soon (7), curious (6), glad (5), politely (5)
depois de 'tea':  the (3), time (2), party (2), and (2), at (1)
```

> **Curiosidade:** o token `s` aparece depois de `'alice'` e `'queen'` porque a edição UTF-8 do Projeto Gutenberg usa apóstrofo tipográfico (`’`, como em `Alice’s`), enquanto a regex `r"[a-zA-Z']+"` considera apenas o apóstrofo reto (`'`), separando `alice` e `s`.

---

## Estrutura de funções

| Função | Responsabilidade |
| --- | --- |
| `criar_contexto_ssl()` | Cria contexto TLS usando os certificados nativos do SO (`truststore`) com fallback padrão. |
| `baixar_livro(url, caminho)` | Baixa o arquivo do livro uma única vez e guarda em disco. |
| `limpar_gutenberg(texto_bruto)` | Remove avisos legais, cabeçalho, rodapé e sumário do Projeto Gutenberg. |
| `carregar_alice(diretorio)` | Localiza (ou baixa) `alice.txt` e devolve o texto limpo. |
| `tokenizar_palavras(texto)` | Divide o texto em uma lista de palavras minúsculas. |
| `treinar_bigrama(palavras)` | Constrói e retorna o mapa `defaultdict(Counter)` de transições entre palavras. |
| `inspecionar_modelo(seguintes, ...)` | Mostra as palavras seguintes mais comuns para uma lista de exemplos. |
| `executar()` | Executa todo o fluxo e retorna o modelo treinado (`seguintes`). |
