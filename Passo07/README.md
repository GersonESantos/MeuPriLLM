# Passo 07 — A Limitação de Contexto do Modelo de Bigrama

Este passo demonstra, em câmera lenta, a principal falha do modelo de bigrama construído nos **Passos 05 e 06** a partir de *Alice's Adventures in Wonderland* (Projeto Gutenberg).

A ideia é colocar o modelo à prova com **dois contextos completamente diferentes** que terminam na **mesma palavra** (`"and"`). Como o bigrama olha exclusivamente para a última palavra e descarta tudo o que veio antes, ele produz exatamente a **mesma continuação** para os dois cenários.

---

## O que o script faz

O arquivo [`Passo07.py`](./Passo07.py) executa cinco etapas principais:

1. **Carregamento e limpeza do texto (`carregar_alice`)**
   - Procura `alice.txt` na pasta atual (`Passo07`) e, se não encontrar, reaproveita automaticamente o arquivo em cache de `../Passo06/alice.txt`, `../Passo05/alice.txt` ou `../Passo04/alice.txt`.
   - Caso não exista em nenhum desses locais, baixa o livro diretamente do Projeto Gutenberg (usando certificados nativos do sistema operacional via `truststore`, quando disponível) e salva em cache.
   - Remove cabeçalhos, rodapés, avisos legais e sumário com `limpar_gutenberg`.

2. **Tokenização em palavras (`tokenizar_palavras`)**
   - Converte o texto para minúsculas e extrai sequências de letras e apóstrofos com `r"[a-zA-Z']+"`, descartando pontuação.

3. **Treinamento do bigrama (`treinar_bigrama`)**
   - Constrói o dicionário `defaultdict(Counter)` contando, para cada palavra, quantas vezes cada próxima palavra apareceu imediatamente após ela.

4. **Continuação a partir apenas da última palavra (`continuar_contexto` e `gerar_texto`)**
   - Extrai apenas a última palavra do contexto (`contexto.split()[-1]`), ignorando todo o restante da frase.
   - Chama `gerar_texto` com `n_palavras=8` e `semente=3` para gerar 8 novas palavras pelo sorteio ponderado.
   - Usa `.split(" ", 1)[1]` para remover a palavra semente (`"and"`) do início da saída, deixando apenas a continuação gerada.

5. **Comparação lado a lado (`executar`)**
   - Exibe os dois contextos distintos (`"the white rabbit checked his pocket watch and"` e `"the duchess threw the baby at alice and"`), mostra suas continuações lado a lado e evidencia que o modelo jogou fora todo o contexto que realmente importava.

---

## Pré-requisitos

- **Python 3.8+** (usa apenas a biblioteca padrão do Python — não requer `pip install`).

---

## Como executar

Dentro da pasta `Passo07`, execute:

```powershell
python Passo07.py
```

### Saída esperada

```text
Contexto A: the white rabbit checked his pocket watch and
Contexto B: the duchess threw the baby at alice and

Ambos terminam na palavra 'and'. Portanto, a previsão do modelo burro é a mesma:

A -> the white rabbit checked his pocket watch and | the queen the matter much matter which wasn
B -> the duchess threw the baby at alice and | the queen the matter much matter which wasn

💡 Continuações idênticas. O modelo jogou fora tudo o que importava.
```

> **O que observar na saída:** embora o Contexto A fale sobre o Coelho Branco checando o relógio de bolso e o Contexto B fale sobre a Duquesa jogando o bebê para Alice, o bigrama gera exatamente a mesma continuação (`the queen the matter much matter which wasn`) para ambos, porque sua memória é de apenas **1 palavra** (`"and"`). Essa incapacidade de "prestar atenção" às palavras anteriores é justamente o problema que o mecanismo de **Atenção** (*Attention*) e os **Transformers** resolvem nos próximos passos.  
> Assim como nos Passos 05 e 06, a palavra `wasn` aparece separada de `t` (de `wasn’t`) porque o texto do Projeto Gutenberg usa apóstrofo tipográfico (`’`), enquanto a regex considera apenas `'`.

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
| `gerar_texto(palavra_inicial, ...)` | Gera texto palavra por palavra por sorteio ponderado a partir da última palavra. |
| `continuar_contexto(contexto, ...)` | Gera a continuação de um texto considerando apenas sua última palavra e removendo a palavra semente do início. |
| `executar()` | Orquestra o carregamento, o treinamento e a demonstração comparativa dos dois contextos. |
