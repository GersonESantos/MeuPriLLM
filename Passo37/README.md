# Passo 37 — Bloco Transformer Completo (`TransformerBlock`)

No **Passo 36**, demonstramos na prática por que **conexões residuais (*shortcut connections*)** impedem o desaparecimento do gradiente em redes profundas. Agora temos absolutamente todas as peças fundamentais prontas e validadas — `MultiHeadAttention` (**Passo 30**), `GPT_CONFIG_124M` (**Passo 31**), `LayerNorm` (**Passo 33**), `GELU` (**Passo 34**), `FeedForward` (**Passo 35**) e conexões residuais (**Passo 36**). Neste passo, unimos todos esses componentes na unidade construtiva central do GPT-2: a classe **`TransformerBlock(nn.Module)`**, validando que o tensor de entrada `(2, 4, 768)` atravessa todo o bloco mantendo exatamente o mesmo formato e contabilizando os **`7.085.568` parâmetros** de um único bloco.

A ideia central combina três conceitos:

- **Arquitetura *Pre-LN* em dois sub-blocos ("olhar ao redor" e "pensar sobre o contexto"):** cada `TransformerBlock` executa dois sub-blocos em sequência, ambos envolvidos pelo mesmo padrão `guardar atalho -> LayerNorm -> subcamada -> Dropout -> somar atalho` ($x \leftarrow x + \text{Dropout}(\text{Subcamada}(\text{LayerNorm}(x)))$). No **sub-bloco 1**, a atenção causal multicabeças (`self.att`) mistura informações *entre* tokens passados e presentes; no **sub-bloco 2**, a rede *Feed-Forward* (`self.ff`) processa cada token *individualmente* em um espaço oculto `4×` mais largo (`768 -> 3072 -> 768`). Aplicar `LayerNorm` *antes* de cada subcamada (*Pre-LayerNorm*, padrão do GPT-2) mantém o caminho residual completamente limpo para o fluxo de gradientes.
- **Invariância dimensional (`(b, tokens, emb_dim) -> (b, tokens, emb_dim)`) para empilhamento arbitrário:** tanto a normalização quanto a atenção multicabeças, o *dropout*, a rede *Feed-Forward* e as somas residuais preservam exatamente o formato `(batch, num_tokens, emb_dim)`. Como a saída de um bloco encaixa perfeitamente como entrada do próximo, basta empilhar `12` instâncias idênticas de `TransformerBlock` para formar o corpo do GPT-2 pequeno (ou `24`, `36`, `48` e `96` blocos em modelos maiores).
- **Orçamento de parâmetros de um único bloco (`7.085.568` parâmetros):** com `GPT_CONFIG_124M` (`emb_dim = 768`, `n_heads = 12`, `qkv_bias = False`), a rede `FeedForward` concentra **`4.722.432` parâmetros (`~66,6%`)**, a `MultiHeadAttention` soma **`2.360.064` parâmetros (`~33,3%`)** e as duas camadas `LayerNorm` acrescentam apenas **`3.072` parâmetros (`~0,04%`)**. A máscara causal registrada via `register_buffer` não entra nessa contagem porque é um buffer fixo, não um parâmetro treinável.

---

## O que o script faz

O arquivo [`passo37.py`](./passo37.py) mantém a execução completamente autocontida (reaproveitando `GPT_CONFIG_124M`, `MultiHeadAttention`, `LayerNorm`, `GELU` e `FeedForward` dos passos anteriores) e monta e testa um `TransformerBlock` completo, organizado em seis etapas principais:

1. **Configuração e constantes (`GPT_CONFIG_124M`, `SEMENTE`, `EPSILON`, `FATOR_EXPANSAO`, `TAMANHO_LOTE`, `NUM_TOKENS`)**
   - Reaproveita o dicionário `GPT_CONFIG_124M` (**Passo 31**) e define `SEMENTE = 123`, `EPSILON = 1e-5`, `FATOR_EXPANSAO = 4`, `TAMANHO_LOTE = 2` e `NUM_TOKENS = 4` para o lote de teste `(2, 4, 768)`.

2. **Componentes reutilizados (`MultiHeadAttention`, `LayerNorm`, `GELU`, `FeedForward`)**
   - Mantém no próprio arquivo as implementações exatas dos **Passos 30, 33, 34 e 35**, preservando o padrão de scripts independentes que podem ser executados diretamente sem dependências cruzadas entre pastas.

3. **Definição da classe `TransformerBlock(nn.Module)`**
   - Em `__init__(self, cfg)`, instancia `self.att` (`MultiHeadAttention` com `d_in = d_out = emb_dim`), `self.ff` (`FeedForward`), duas camadas independentes de normalização (`self.norm1` e `self.norm2`) e `self.drop_shortcut = nn.Dropout(cfg["drop_rate"])`.
   - Em `forward(self, x)`, executa o sub-bloco de atenção (`shortcut = x` $\to$ `norm1` $\to$ `att` $\to$ `drop_shortcut` $\to$ `+ shortcut`) seguido pelo sub-bloco *Feed-Forward* (`shortcut = x` $\to$ `norm2` $\to$ `ff` $\to$ `drop_shortcut` $\to$ `+ shortcut`), devolvendo o tensor no mesmo formato `(b, tokens, emb_dim)`.

4. **Instanciação reproduzível e criação do lote de teste (`criar_bloco_transformer`, `criar_entrada_exemplo`)**
   - Fixa `torch.manual_seed(123)` antes de criar `bloco = TransformerBlock(GPT_CONFIG_124M)` e o tensor aleatório `entrada = torch.rand(2, 4, 768)` (`2` sequências de `4` tokens com `768` dimensões cada).

5. **Contagem de parâmetros e exibição dos resultados (`contar_parametros`, `exibir_resultados`)**
   - Soma `p.numel()` sobre `bloco.parameters()` e imprime lado a lado os formatos de entrada e saída (confirmando que são idênticos) seguidos do total de parâmetros formatado com separador de milhares.

6. **Orquestração (`executar`)**
   - Reproduz a sequência exata de inicialização do notebook, executa `saida = bloco(entrada)`, exibe o resumo no terminal e retorna `(config, bloco, entrada, saida)` para eventual inspeção ou reutilização.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`torch`** (PyTorch) instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo37`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo37.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo37.py
```

### Saída esperada

```text
entrada: (2, 4, 768)
saída  : (2, 4, 768)  <- mesmo formato, por isso podemos empilhar blocos indefinidamente

parâmetros em um bloco: 7,085,568
```

> **O que observar na saída:**
> - **Formato idêntico na entrada e na saída (`(2, 4, 768) -> (2, 4, 768)`):** durante a passagem direta, os vetores são normalizados por `norm1`, divididos em `12` cabeças de `64` dimensões dentro de `att`, recombinados, somados ao atalho residual, normalizados por `norm2`, expandidos para `3.072` dimensões e contraídos para `768` em `ff`, e somados ao segundo atalho residual — terminando com o mesmíssimo formato `(2, 4, 768)`.
> - **De onde vêm exatamente os `7.085.568` parâmetros de um bloco:**
>   - `self.att` (`MultiHeadAttention`, `qkv_bias=False`): `W_query` ($768 \times 768$), `W_key` ($768 \times 768$), `W_value` ($768 \times 768$) e `out_proj` ($768 \times 768 + 768$) $= 3 \times 589.824 + 590.592 = 2.360.064$ parâmetros (a `mask` de $1.024 \times 1.024$ é buffer, não parâmetro);
>   - `self.ff` (`FeedForward`): `Linear(768, 3072)` ($2.362.368$) $+$ `GELU()` ($0$) $+$ `Linear(3072, 768)` ($2.360.064$) $= 4.722.432$ parâmetros;
>   - `self.norm1` (`LayerNorm(768)`): `scale` ($768$) $+$ `shift` ($768$) $= 1.536$ parâmetros;
>   - `self.norm2` (`LayerNorm(768)`): `scale` ($768$) $+$ `shift` ($768$) $= 1.536$ parâmetros;
>   - `self.drop_shortcut` (`nn.Dropout(0.1)`): $0$ parâmetros treináveis;
>   - **Total em 1 `TransformerBlock`:** $2.360.064 + 4.722.432 + 1.536 + 1.536 = 7.085.568$ parâmetros.
>   - **Nos `12` blocos do GPT-2 pequeno (`n_layers = 12`):** $12 \times 7.085.568 = 85.026.816$ parâmetros (o restante até os `~163M` totais — ou `~124M` com *weight tying* — virá das tabelas de embeddings e da cabeça de saída linear para o vocabulário de `50.257` tokens).
> - **Duas `LayerNorm` distintas (`norm1` e `norm2`), mas um único `drop_shortcut`:** cada `LayerNorm` possui seus próprios parâmetros aprendíveis `scale` e `shift`, pois a distribuição de ativações antes da atenção difere da distribuição antes da rede *Feed-Forward* — por isso precisamos de duas instâncias separadas. Já `nn.Dropout` não tem parâmetros treináveis (apenas sorteia uma nova máscara aleatória a cada chamada em modo `.train()`), podendo ser reutilizado nos dois sub-blocos sem conflito.
>
> **Por que isso importa:** o `TransformerBlock` é o "tijolo" definitivo de todo LLM baseado em Transformer. Com ele pronto e testado, só falta envolver uma pilha de `n_layers = 12` blocos entre a camada de entrada (**embeddings de token + embeddings posicionais + dropout**) e a camada de saída (**`LayerNorm` final + projeção linear para `vocab_size = 50.257` logits**) para montar a arquitetura completa do **`GPTModel`** no próximo passo.

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `MultiHeadAttention` | Subclasse de `torch.nn.Module` (Passo 30) que executa autoatenção causal multicabeças com projeções `Q`/`K`/`V`, máscara triangular em `register_buffer`, *dropout* e `out_proj`. |
| `LayerNorm` | Subclasse de `torch.nn.Module` (Passo 33) que normaliza o último eixo para média `~0` e variância `~1` (`unbiased=False`) com parâmetros treináveis `scale` e `shift`. |
| `GELU` | Subclasse de `torch.nn.Module` (Passo 34) que aplica a aproximação via `tanh` da função de ativação GELU elemento a elemento. |
| `FeedForward` | Subclasse de `torch.nn.Module` (Passo 35) que expande cada token `4×` (`768 -> 3072`), aplica `GELU` e contrai de volta a `768`. |
| `TransformerBlock` | Subclasse de `torch.nn.Module` que combina atenção multicabeças, rede *Feed-Forward*, duas `LayerNorm` (Pre-LN), *dropout* e duas conexões residuais em um bloco completo do GPT-2. |
| `TransformerBlock.__init__(cfg)` | Instancia `self.att`, `self.ff`, `self.norm1`, `self.norm2` e `self.drop_shortcut` a partir dos hiperparâmetros de `cfg`. |
| `TransformerBlock.forward(x)` | Executa o sub-bloco de atenção e o sub-bloco *Feed-Forward* com atalhos residuais (`x + drop(subcamada(norm(x)))`), preservando o formato `(b, tokens, emb_dim)`. |
| `criar_bloco_transformer(cfg, semente)` | Instancia `TransformerBlock` a partir de `cfg`, com suporte opcional a `torch.manual_seed(semente)`. |
| `criar_entrada_exemplo(tamanho_lote, num_tokens, emb_dim, semente)` | Gera o tensor aleatório uniforme `(2, 4, 768)` via `torch.rand` para validação do bloco. |
| `contar_parametros(modulo)` | Soma `p.numel()` sobre todos os tensores de parâmetros treináveis de `modulo`. |
| `exibir_resultados(entrada, saida, bloco)` | Imprime os formatos de entrada/saída (confirmando preservação) e o total de parâmetros do `TransformerBlock`. |
| `executar(cfg, semente)` | Fixa a semente, instancia `TransformerBlock(GPT_CONFIG_124M)`, executa sobre `(2, 4, 768)`, exibe os resultados e retorna `(config, bloco, entrada, saida)`. |
