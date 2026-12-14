# Passo 06 — Geração de Texto com o Modelo de Bigrama

Este passo coloca em prática o modelo de bigrama treinado no **Passo 05** para gerar texto automaticamente a partir de *Alice's Adventures in Wonderland* (Projeto Gutenberg).

A geração segue a regra do **"dado viciado"** (*weighted die*): partindo de uma palavra inicial, o script consulta todas as palavras que já apareceram imediatamente depois dela no livro, sorteia a próxima palavra com probabilidade proporcional à sua frequência e repete o processo palavra por palavra.

---

## O que o script faz

O arquivo [`Passo06.py`](./Passo06.py) executa cinco etapas principais:

1. **Carregamento e limpeza do texto (`carregar_alice`)**
   - Procura `alice.txt` na pasta atual (`Passo06`) e, se não encontrar, reaproveita automaticamente o arquivo em cache de `../Passo05/alice.txt` ou `../Passo04/alice.txt`.
   - Caso não exista em nenhum desses locais, baixa o livro diretamente do Projeto Gutenberg (usando certificados nativos do sistema operacional via `truststore`, quando disponível) e salva em cache.
   - Remove cabeçalhos, rodapés, avisos legais e sumário com `limpar_gutenberg`.

2. **Tokenização em palavras (`tokenizar_palavras`)**
   - Converte o texto para minúsculas e extrai sequências de letras e apóstrofos com `r"[a-zA-Z']+"`, descartando pontuação.

3. **Treinamento do bigrama (`treinar_bigrama`)**
   - Constrói o dicionário `defaultdict(Counter)` contando, para cada palavra, quantas vezes cada próxima palavra apareceu imediatamente após ela.

4. **Geração de texto ponderada (`gerar_texto`)**
   - Cria um gerador pseudoaleatório local (`random.Random(semente)`) para garantir resultados reproduzíveis.
   - A cada iteração, olha **apenas para a última palavra gerada** (`saida[-1]`) — a única memória do modelo de bigrama.
   - Se chegar a um beco sem saída (uma palavra que só apareceu no fim do livro ou fora do vocabulário), reinicia escolhendo uma palavra aleatória do texto com `rng.choice(palavras)`.
   - Caso contrário, sorteia a próxima palavra com `rng.choices(candidatas, weights=frequencias)[0]`, dando maior chance às transições mais frequentes no livro.

5. **Execução das amostras (`executar`)**
   - Gera duas sequências de 40 palavras adicionais: uma começando por `"alice"` (`semente=7`) e outra começando por `"the"` (`semente=99`).

---

## Pré-requisitos

- **Python 3.8+** (usa apenas a biblioteca padrão do Python — não requer `pip install`).

---

## Como executar

Dentro da pasta `Passo06`, execute:

```powershell
python Passo06.py
```

### Saída esperada

```text
🎲 O MODELO DE LINGUAGEM MAIS BURRO DO MUNDO DIZ:

alice felt that is the queen the house if i can t be said the other ladder why what are old conger eel that it was going to it was in my own business there was no chance of its voice

the others we had been would not notice of white but alas for any of escape so much the little of meaning and considered a cushion resting their own mind that came running out now tell it s the court of
```

> **O que observar na saída:** pares e trechos curtos soam autenticamente como *Alice* (`"alice felt"`, `"the queen"`, `"old conger eel"`, `"my own business"`, `"there was no chance of"`, `"the court of"`), mas a frase inteira não mantém sentido global. Isso acontece porque o modelo de bigrama tem apenas **1 palavra de memória** — exatamente o limite que redes neurais e *Transformers* vêm resolver nos próximos passos.  
> Assim como no Passo 05, contrações como `can’t` e `it’s` aparecem separadas (`can t`, `it s`) porque o texto do Projeto Gutenberg usa apóstrofo tipográfico (`’`), enquanto a regex considera apenas `'`.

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
| `executar()` | Orquestra o carregamento, o treinamento e a exibição das duas amostras geradas. |
