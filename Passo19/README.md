# Passo 19 — Embeddings Manuais em Escala Reduzida para Autoatenção

No **Passo 18**, concluímos a preparação de dados na escala do vocabulário real do GPT-2, produzindo tensores de entrada com formato `(8, 4, 256)` — oito sequências de quatro tokens, cada token representado por `256` números. A partir deste passo, entramos no coração do Transformer: o mecanismo de **autoatenção** (*self-attention*). Assim como reduzimos a tabela de *embeddings* para `6 × 3` no **Passo 17** para enxergar o que acontecia por baixo dos panos, aqui criamos **seis pequenos *embeddings* escritos à mão** (`6 × 3`) para a frase *"the mad hatter poured more tea"*, permitindo acompanhar cada número durante os cálculos dos próximos passos.

A ideia central combina três conceitos:

- **Um tensor 2D de *embeddings* (`6 × 3`):** cada linha do tensor `entradas` representa um token da sequência (`x^1` a `x^6`), e cada coluna representa uma das `3` dimensões do vetor de *embedding*. É a versão em miniatura de uma sequência `(comprimento, dimensao_embedding)` saída da etapa de *embeddings* do Passo 18.
- **Números manuais para enxergar a matemática:** acompanhar produtos escalares, pontuações de atenção, *softmax* e vetores de contexto em `256` ou `768` dimensões seria inviável a olho nu. Reduzindo para `6` tokens e `3` números por token, conseguimos conferir cada conta passo a passo.
- **Proximidade proposital entre vetores relacionados:** observe que `"mad"` (`[0.55, 0.87, 0.66]`) e `"hatter"` (`[0.57, 0.85, 0.64]`) possuem coordenadas quase idênticas. Nos próximos passos, veremos a autoatenção identificar automaticamente essa proximidade por meio do produto escalar e dar maior peso a tokens mais alinhados entre si.

---

## O que o script faz

O arquivo [`passo19.py`](./passo19.py) prepara o conjunto de *embeddings* de demonstração que servirá de base para construir a autoatenção nos próximos passos, em três etapas principais:

1. **Definição dos tokens e vetores manuais (`PALAVRAS`, `VALORES_EMBEDDINGS`)**
   - Define os `6` tokens da frase de exemplo: `["the", "mad", "hatter", "poured", "more", "tea"]`.
   - Armazena as coordenadas manuais de `3` dimensões correspondentes a `x^1` até `x^6`.

2. **Construção do tensor PyTorch (`criar_embeddings_exemplo`)**
   - Converte a lista `VALORES_EMBEDDINGS` em um tensor `torch.float32` com formato `(6, 3)` (`6` tokens × `3` dimensões).

3. **Inspeção visual do formato e dos vetores (`exibir_embeddings`, `executar`)**
   - Imprime `entradas.shape` (`torch.Size([6, 3])`) seguido de cada token `x^1..x^6` ao lado do seu vetor 3D.
   - Retorna `(entradas, PALAVRAS)` para eventual reutilização ou inspeção interativa.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`torch`** (PyTorch) instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo19`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo19.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo19.py
```

### Saída esperada

```text
torch.Size([6, 3]) -> 6 tokens, 3 dimensões cada

x^1  the      -> [0.43, 0.15, 0.89]
x^2  mad      -> [0.55, 0.87, 0.66]
x^3  hatter   -> [0.57, 0.85, 0.64]
x^4  poured   -> [0.22, 0.58, 0.33]
x^5  more     -> [0.77, 0.25, 0.10]
x^6  tea      -> [0.05, 0.80, 0.55]
```

> **O que observar na saída:**
> - **Linhas = tokens, colunas = dimensões:** `torch.Size([6, 3])` indica `6` linhas (um vetor por palavra da frase) e `3` colunas (os três números que descrevem cada palavra neste espaço reduzido).
> - **Vetores parecidos apontam em direções parecidas:** compare `x^2` (`mad`: `[0.55, 0.87, 0.66]`) com `x^3` (`hatter`: `[0.57, 0.85, 0.64]`) — os valores são quase iguais nas três dimensões, ao contrário de `x^5` (`more`: `[0.77, 0.25, 0.10]`).
> - **Mesma estrutura, escala didática:** em um modelo real, os vetores vêm das camadas `torch.nn.Embedding` somadas às posições (Passo 18) e incluem uma dimensão extra de *batch* `(batch_size, seq_len, d_in)`. Aqui removemos o *batch* e reduzimos `d_in` para `3` para focar apenas na mecânica da atenção.
>
> **Por que isso importa:** a autoatenção transforma cada vetor isolado `x^i` em um **vetor de contexto** enriquecido por todas as outras palavras da frase. Ter esses seis vetores `3D` fixos e legíveis permite visualizar exatamente como cada token calcula quanto deve "prestar atenção" nos demais nos próximos passos (pontuações por produto escalar, pesos via *softmax*, matrizes `Q/K/V`, máscara causal e múltiplas cabeças).

---

## Estrutura de funções

| Função | Responsabilidade |
| --- | --- |
| `criar_embeddings_exemplo(valores)` | Converte a lista de coordenadas manuais em um tensor `torch.float32` com formato `(6, 3)`. |
| `exibir_embeddings(entradas, palavras)` | Imprime o formato (`shape`) do tensor e lista cada token `x^1..x^6` com seu respectivo vetor de `3` dimensões. |
| `executar()` | Orquestra a criação do tensor de exemplo, exibe o formato e os vetores e retorna `(entradas, PALAVRAS)`. |
