# Explicação — O Modelo de Linguagem Mais "Burro" do Mundo

## Texto original (Priyanka)

> **🎲 Step 1 · The Dumbest Language Model in the World**  
> *(Chapter 1: what an LLM actually is)*
>
> Before we build something impressive, let's build something **terrible** — on purpose. It takes ten lines, it runs instantly, and it will teach you more about why transformers exist than any diagram.
>
> **The rules of the game.** Read all of *Alice*. For every word, write down which words came after it. To generate text: look at the last word, and roll a weighted die over the words that followed it in the book.
>
> That's it. That is a real (if ancient) language model — a *bigram* model. It has exactly **one word of memory**.

---

## Tradução livre para PT-BR

> **🎲 Passo 1 · O Modelo de Linguagem Mais "Burro" do Mundo**  
> *(Capítulo 1: o que um LLM realmente é)*
>
> Antes de construir algo impressionante, vamos construir algo **terrível** — de propósito. Leva dez linhas, roda instantaneamente e vai ensinar mais sobre o porquê de os *transformers* existirem do que qualquer diagrama.
>
> **As regras do jogo.** Leia todo o livro de *Alice*. Para cada palavra, anote quais palavras vieram depois dela. Para gerar texto: olhe para a última palavra e jogue um dado viciado (ponderado) entre as palavras que a seguiram no livro.
>
> Só isso. Isso é um modelo de linguagem real (embora antigo) — um modelo de **bigrama**. Ele tem exatamente **uma palavra de memória**.

---

## Explicação ponto a ponto

### 1. Por que começar por um modelo "terrível"?
A autora quer mostrar a essência de qualquer LLM sem matemática complexa: no fundo, todo modelo de linguagem tenta **prever a próxima palavra com base no que veio antes**. Ao rodar um modelo extremamente simples e ver que ele gera frases sem sentido global, fica claro na prática *qual problema* as redes neurais e os **Transformers** (como GPT, Gemini e Claude) foram criados para resolver.

### 2. Treinamento ("anotar quais palavras vieram depois")
É exatamente o que implementamos em `treinar_bigrama()` no [`passo05.py`](./passo05.py): o algoritmo lê *Alice* inteiro e monta uma tabela de frequências indicando quantas vezes cada palavra apareceu imediatamente após outra.

### 3. Geração com "dado viciado" (*weighted die*)
Na hora de gerar uma frase nova, o modelo não escolhe sempre a palavra mais frequente (senão ficaria preso em repetições) nem escolhe de forma totalmente aleatória. Ele faz um **sorteio proporcional à frequência**:

- Na execução do Passo 05, depois de `'very'` veio `'much'` (10 vezes) e `'politely'` (5 vezes).
- No "dado viciado", `'much'` tem o **dobro de probabilidade** de ser sorteada em relação a `'politely'`.

### 4. Por que "bigrama" e "uma palavra de memória"?
- **Bigrama** significa par de **2 palavras consecutivas** (`palavra_atual -> proxima_palavra`).
- Para decidir a próxima palavra, o modelo olha **somente para a última palavra gerada** e ignora todo o resto da frase.
- Por isso ele acerta conexões curtas (como `"very much"` ou `"tea party"`), mas perde completamente o assunto da frase poucos passos depois — diferente de um **Transformer**, que consegue prestar atenção em milhares de palavras anteriores ao mesmo tempo.
