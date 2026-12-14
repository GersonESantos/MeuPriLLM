# Passo 39 — Contagem de Parâmetros, *Weight Tying* e Memória do GPT-2

No **Passo 38**, reunimos todas as peças construídas ao longo da jornada na classe completa **`GPTModel(nn.Module)`** e confirmamos a passagem direta de ponta a ponta transformando um lote de IDs de tokens `(2, 4)` em `(2, 4, 50257)` *logits*. Neste passo, fazemos a auditoria quantitativa do modelo recém-construído: somamos todos os parâmetros treináveis de `GPTModel(GPT_CONFIG_124M)` (**`163.009.536`**), explicamos exatamente de onde vem o famoso número **`"124M"`** do artigo do GPT-2 (**`124.412.160`** quando aplicamos ***weight tying*** entre `tok_emb` e `out_head`), calculamos o consumo de memória dos pesos em `float32` (**`621,8 MB`**) e colocamos esse tamanho em perspectiva frente ao **GPT-3** (`~1.400×` maior, usando a mesma arquitetura).

A ideia central combina três conceitos:

- **Contagem exata de parâmetros treináveis (`sum(p.numel() for p in model.parameters())`):** no PyTorch, cada tensor marcado como `nn.Parameter` dentro de `nn.Embedding`, `nn.Linear` e `LayerNorm` é exposto recursivamente por `model.parameters()`, enquanto buffers fixos (como a máscara causal `self.mask` registrada via `register_buffer`) ficam de fora. Somando `p.numel()` (número de elementos escalares de cada tensor), obtemos exatamente **`163.009.536` parâmetros** na nossa implementação completa do GPT-2 pequeno.
- ***Weight tying* e a origem do famoso `"124M"` (`163.009.536 - 38.597.376 = 124.412.160`):** tanto a tabela de embeddings de entrada `tok_emb` (`Embedding(50257, 768)`) quanto a cabeça linear de saída `out_head` (`Linear(768, 50257, bias=False)`) são matrizes de exatamente **`38.597.376`** números que mapeiam entre o vocabulário e o espaço de embeddings — uma na ida (`ID -> vetor`) e outra na volta (`vetor -> logits`). No artigo original do GPT-2, essas duas camadas **compartilham a mesma matriz de pesos** (*weight tying*), reduzindo a contagem de `163.009.536` para **`124.412.160` (`~124M`)** parâmetros; na nossa implementação mantemos as duas matrizes separadas por clareza didática.
- **Consumo de memória em `float32` (`621,8 MB`) e escala até o GPT-3 (`~1.400×`):** por padrão no PyTorch, cada peso é armazenado como `float32` (`4 bytes`), logo apenas os pesos de `GPTModel` ocupam $163.009.536 \times 4 / 1024^2 \approx 621{,}8\text{ MB}$ em RAM/VRAM (antes de somar gradientes, estados do otimizador e ativações durante o treino). Escalar essa mesma arquitetura — apenas aumentando `n_layers`, `emb_dim` e `n_heads` — leva aos `175` bilhões de parâmetros do GPT-3, cerca de **`~1.400×` maior** que o GPT-2 de `124M`.

---

## O que o script faz

O arquivo [`passo39.py`](./passo39.py) mantém a execução completamente autocontida (reaproveitando `GPT_CONFIG_124M`, `MultiHeadAttention`, `LayerNorm`, `GELU`, `FeedForward`, `TransformerBlock` e `GPTModel` dos passos anteriores), instancia o modelo completo e contabiliza seus parâmetros e uso de memória, organizado em seis etapas principais:

1. **Configuração e constantes (`GPT_CONFIG_124M`, `SEMENTE`, `EPSILON`, `FATOR_EXPANSAO`, `BYTES_POR_FLOAT32`, `BYTES_POR_MIB`)**
   - Reaproveita o dicionário `GPT_CONFIG_124M` (**Passo 31**), fixa `SEMENTE = 123` e define as constantes de conversão de memória (`BYTES_POR_FLOAT32 = 4` e `BYTES_POR_MIB = 1024**2`) para o cálculo em `float32`.

2. **Componentes reutilizados (`MultiHeadAttention`, `LayerNorm`, `GELU`, `FeedForward`, `TransformerBlock`, `GPTModel`)**
   - Mantém no próprio arquivo as implementações exatas dos **Passos 30, 33, 34, 35, 37 e 38**, preservando o padrão de scripts independentes que podem ser executados diretamente sem dependências cruzadas entre pastas.

3. **Instanciação reproduzível do modelo (`criar_modelo_gpt`)**
   - Fixa opcionalmente `torch.manual_seed(semente)` e instancia `GPTModel(cfg)` com todos os `12` blocos Transformer, tabelas de embeddings e cabeça linear de saída.

4. **Contagem de parâmetros totais e com *weight tying* (`contar_parametros`, `contar_parametros_com_weight_tying`)**
   - `contar_parametros(modulo)` soma `p.numel()` sobre todos os parâmetros de qualquer `nn.Module`.
   - `contar_parametros_com_weight_tying(modelo)` subtrai `contar_parametros(modelo.out_head)` (`38.597.376`) do total do modelo (`163.009.536`), revelando o valor clássico de **`124.412.160`** parâmetros do GPT-2 pequeno.

5. **Cálculo de memória e exibição dos resultados (`calcular_memoria_mb`, `exibir_resultados`)**
   - Converte o total de parâmetros em megabytes binários (`total_parametros * 4 / 1024**2`) na precisão `float32` e imprime o resumo completo no terminal, incluindo a comparação de escala com o GPT-3.

6. **Orquestração (`executar`)**
   - Reproduz exatamente a célula do notebook original, executa a contagem de parâmetros e o cálculo de memória sobre `GPTModel(GPT_CONFIG_124M)`, exibe o resumo no terminal e retorna `(config, modelo, total_parametros, parametros_compartilhados, memoria_mb)` para eventual inspeção ou reutilização.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`torch`** (PyTorch) instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo39`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo39.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo39.py
```

### Saída esperada

```text
Total de parâmetros: 163,009,536
Com weight tying (como no artigo): 124,412,160  <- eis o famoso '124M'

Memória em float32: 621.8 MB    (4 bytes por número)

Para ter noção de escala: o GPT-3 é ~1.400x maior que isto. Mesmo código. Mais dele.
```

> **O que observar na saída:**
> - **Decomposição exata dos `163.009.536` parâmetros do `GPTModel`:**
>   - `self.tok_emb` (`Embedding(50257, 768)`): $50.257 \times 768 = 38.597.376$ parâmetros (`23,7%`);
>   - `self.pos_emb` (`Embedding(1024, 768)`): $1.024 \times 768 = 786.432$ parâmetros (`0,5%`);
>   - `self.drop_emb` (`Dropout(0.1)`): $0$ parâmetros treináveis;
>   - `self.trf_blocks` (`12 × TransformerBlock`): $12 \times 7.085.568 = 85.026.816$ parâmetros (`52,2%`, **Passo 37**);
>   - `self.final_norm` (`LayerNorm(768)`): `scale` ($768$) $+$ `shift` ($768$) $= 1.536$ parâmetros (`~0,001%`);
>   - `self.out_head` (`Linear(768, 50257, bias=False)`): $768 \times 50.257 = 38.597.376$ parâmetros (`23,7%`);
>   - **Total sem *weight tying*:** $38.597.376 + 786.432 + 85.026.816 + 1.536 + 38.597.376 = 163.009.536$ parâmetros.
> - **Por que o *weight tying* remove exatamente `38.597.376` parâmetros (`~23,7%` do modelo):** como `tok_emb.weight` e `out_head.weight` possuem o mesmo formato `(50257, 768)`, reutilizar a mesma matriz nas duas pontas (`model.out_head.weight = model.tok_emb.weight`) elimina a duplicação de `38.597.376` números, resultando em $163.009.536 - 38.597.376 = 124.412.160$ parâmetros — a origem exata do apelido **"GPT-2 124M"**.
> - **Entendendo a conta de memória (`621,8 MB`) e o impacto da precisão:**
>   - Em `float32` (`4 bytes` por parâmetro): $163.009.536 \times 4 = 652.038.144\text{ bytes} \div 1.048.576 \approx 621{,}8\text{ MB}$ (com *weight tying*, cairia para `~474,6 MB`);
>   - Em meia precisão (`float16` ou `bfloat16`, `2 bytes` por parâmetro): o consumo cai pela metade para `~310,9 MB` (ou `~237,3 MB` com *weight tying*);
>   - **Importante durante o treinamento:** esses `621,8 MB` cobrem *apenas* os pesos do modelo. Em treino com `AdamW` em `float32`, precisamos armazenar também gradientes (`4 bytes`) e dois momentos do otimizador (`8 bytes`), somando `16 bytes` por parâmetro (`~2,4 GB` apenas para estado do modelo, fora as ativações do lote).
> - **A escala até o GPT-3 (`~1.400×`):** o GPT-3 original possui `175` bilhões de parâmetros ($175.000.000.000 / 124.412.160 \approx 1.406{,}6\times$), construídos com essencialmente o mesmo código (`n_layers = 96`, `emb_dim = 12.288`, `n_heads = 96`, `context_length = 2.048`), o que já exigiria cerca de `~700 GB` apenas para guardar os pesos em `float32`.
>
> **Por que isso importa:** medir parâmetros e memória fecha o diagnóstico arquitetural do nosso `GPTModel` e mostra por que decisões aparentemente simples (como *weight tying* e precisão numérica) fazem tanta diferença em LLMs reais. Com a arquitetura completa e auditada, o próximo passo é transformar os *logits* produzidos pelo modelo em texto gerado token a token (*autoregressive text generation*).

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `MultiHeadAttention` | Subclasse de `torch.nn.Module` (Passo 30) que executa autoatenção causal multicabeças com projeções `Q`/`K`/`V`, máscara triangular em `register_buffer`, *dropout* e `out_proj`. |
| `LayerNorm` | Subclasse de `torch.nn.Module` (Passo 33) que normaliza o último eixo para média `~0` e variância `~1` (`unbiased=False`) com parâmetros treináveis `scale` e `shift`. |
| `GELU` | Subclasse de `torch.nn.Module` (Passo 34) que aplica a aproximação via `tanh` da função de ativação GELU elemento a elemento. |
| `FeedForward` | Subclasse de `torch.nn.Module` (Passo 35) que expande cada token `4×` (`768 -> 3072`), aplica `GELU` e contrai de volta a `768`. |
| `TransformerBlock` | Subclasse de `torch.nn.Module` (Passo 37) que combina atenção multicabeças, rede *Feed-Forward*, duas `LayerNorm` (Pre-LN), *dropout* e duas conexões residuais em um bloco do GPT-2. |
| `GPTModel` | Subclasse de `torch.nn.Module` (Passo 38) que implementa a arquitetura completa do GPT-2 (embeddings de token e de posição, *dropout*, pilha de `12` `TransformerBlock`, `LayerNorm` final e cabeça linear de saída). |
| `criar_modelo_gpt(cfg, semente)` | Instancia `GPTModel` a partir de `cfg`, com suporte opcional a `torch.manual_seed(semente)`. |
| `contar_parametros(modulo)` | Soma `p.numel()` sobre todos os tensores de parâmetros treináveis de `modulo`. |
| `contar_parametros_com_weight_tying(modelo)` | Calcula o total de parâmetros descontando `modelo.out_head` (`38.597.376`), refletindo o *weight tying* do artigo do GPT-2 (`124.412.160`). |
| `calcular_memoria_mb(total_parametros, bytes_por_parametro)` | Converte a contagem de parâmetros em consumo de memória em megabytes binários (`MiB`, exibidos como `MB`) para a precisão especificada (`float32` = `4 bytes`). |
| `exibir_resultados(total_parametros, parametros_compartilhados, memoria_mb)` | Imprime o total de parâmetros, a contagem com *weight tying*, o consumo de memória em `float32` e a nota de escala comparando com o GPT-3. |
| `executar(cfg, semente)` | Instancia `GPTModel(GPT_CONFIG_124M)`, calcula parâmetros e memória, exibe o resumo no terminal e retorna `(config, modelo, total_parametros, parametros_compartilhados, memoria_mb)`. |
