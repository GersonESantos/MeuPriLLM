# Passo 30 — Atenção Multicabeças Causal (`MultiHeadAttention`)

Nos **Passos 26 a 29**, montamos separadamente cada peça da atenção moderna: encapsulamos projeções treináveis `Q`, `K` e `V` em `nn.Module` com `nn.Linear` (**Passo 26**), aplicamos a máscara causal triangular com `-inf` antes do *softmax* (**Passos 27 e 28**) e adicionamos *dropout* sobre os pesos de atenção (**Passo 29**). Neste passo, reunimos todos esses ingredientes em uma única classe pronta para produção — **`MultiHeadAttention`** — com suporte a ***batches*** e **múltiplas cabeças executadas em paralelo**. Esta é exatamente a classe que será utilizada dentro de todos os modelos GPT daqui em diante.

A ideia central combina três conceitos:

- **Divisão em múltiplas cabeças sem *loops* (`.view()` + `.transpose(1, 2)`):** em vez de instanciar várias cabeças de atenção separadas, projetamos `x` uma única vez para `d_out` (`(b, tokens, d_out)`) e dividimos o último eixo em `(num_heads, head_dim)` — onde `head_dim = d_out // num_heads` (no GPT-2, `768 // 12 = 64`; neste exemplo, `4 // 2 = 2`). Em seguida, `.transpose(1, 2)` leva `heads` para frente de `tokens` (`(b, heads, tokens, head_dim)`), permitindo que uma única multiplicação matricial `consultas @ chaves.transpose(2, 3)` calcule todas as cabeças de todas as frases do lote simultaneamente.
- **Máscara causal em `register_buffer` + *dropout* + recorte dinâmico:** ao registrar a matriz triangular superior com `self.register_buffer("mask", torch.triu(...))`, o PyTorch guarda a máscara junto ao módulo (ela acompanha `.to(device)` para a GPU e é salva no `state_dict`), mas o otimizador a ignora por não ser um parâmetro treinável. No `forward()`, recortamos `self.mask.bool()[:num_tokens, :num_tokens]` para suportar sequências mais curtas que `context_length`, aplicamos `masked_fill_(..., -torch.inf)` *in-place*, escalamos por $\sqrt{\text{head\_dim}}$, normalizamos com *softmax* e aplicamos `self.dropout(...)`.
- **Recombinação das cabeças (`.contiguous().view(...)`) e projeção de saída (`out_proj`):** após `(pesos @ valores)` retornar `(b, heads, tokens, head_dim)`, transpomos de volta para `(b, tokens, heads, head_dim)`, chamamos `.contiguous()` para reorganizar o layout de memória antes de reagrupar os eixos com `.view(b, num_tokens, d_out)`, e passamos o resultado pela camada linear `self.out_proj = nn.Linear(d_out, d_out)` para misturar o conhecimento especializado de cada cabeça em uma representação final coerente.

---

## O que o script faz

O arquivo [`passo30.py`](./passo30.py) reaproveita os *embeddings* manuais do **Passo 19** e consolida todas as evoluções dos **Passos 26 a 29** no módulo completo `MultiHeadAttention`, organizado em cinco etapas principais:

1. **Definição da classe `MultiHeadAttention(nn.Module)`**
   - Em `__init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False)`, valida que `d_out % num_heads == 0`, calcula `self.head_dim = d_out // num_heads`, instancia `W_query`, `W_key`, `W_value`, `out_proj` e `dropout`, e registra a máscara causal triangular superior `mask` via `self.register_buffer(...)`.
   - Em `forward(self, x)`, transforma o tensor de entrada seguindo o fluxo exato de formatos:
     - Entrada: `(b, tokens, d_in)` → projeções `Q, K, V`: `(b, tokens, d_out)`
     - Divisão em cabeças (`.view(...).transpose(1, 2)`): `(b, heads, tokens, head_dim)`
     - Pontuações + máscara causal + *softmax* + *dropout*: `(b, heads, tokens, tokens)`
     - Contexto por cabeça (`pesos @ valores`): `(b, heads, tokens, head_dim)`
     - Concatenação das cabeças (`.transpose(1, 2).contiguous().view(...)`) + `self.out_proj(...)`: `(b, tokens, d_out)`.

2. **Construção dos *embeddings* e do lote de exemplo (`criar_embeddings_exemplo`, `criar_lote_exemplo`)**
   - Monta o tensor `entradas` (`torch.float32`, formato `(6, 3)`) para `["the", "mad", "hatter", "poured", "more", "tea"]` e empilha duas cópias idênticas com `torch.stack(..., dim=0)`, produzindo `lote` de formato `(2, 6, 3)`.

3. **Instanciação reproduzível do módulo (`criar_atencao_multicabecas`)**
   - Fixa `torch.manual_seed(123)` e instancia `MultiHeadAttention(d_in=3, d_out=4, context_length=6, dropout=0.0, num_heads=2, qkv_bias=False)`.

4. **Passagem direta em lote (`executar`)**
   - Executa `saida = mha(lote)`, transformando `(2, 6, 3) -> (2, 6, 4)` com as `2` cabeças (`head_dim = 2`) calculadas em paralelo e combinadas por `out_proj`.

5. **Exibição dos formatos, vetores de contexto e retorno (`exibir_resultados`, `executar`)**
   - Imprime os formatos de entrada e saída, exibe o tensor completo `saida` (`(2, 6, 4)`), celebra o marco com a mensagem final e retorna `(entradas, lote, mha, saida)` para eventual reutilização ou inspeção interativa.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`torch`** (PyTorch) instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo30`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo30.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo30.py
```

### Saída esperada

```text
entrada: (2, 6, 3)
saída  : (2, 6, 4)   (2 frases, 6 tokens, 4 números cada)

vetores de contexto (MultiHeadAttention):
 tensor([[[ 0.1184,  0.3120, -0.0847, -0.5774],
         [ 0.0178,  0.3221, -0.0763, -0.4225],
         [-0.0147,  0.3259, -0.0734, -0.3721],
         [-0.0116,  0.3138, -0.0708, -0.3624],
         [-0.0117,  0.2973, -0.0698, -0.3543],
         [-0.0132,  0.2990, -0.0689, -0.3490]],

        [[ 0.1184,  0.3120, -0.0847, -0.5774],
         [ 0.0178,  0.3221, -0.0763, -0.4225],
         [-0.0147,  0.3259, -0.0734, -0.3721],
         [-0.0116,  0.3138, -0.0708, -0.3624],
         [-0.0117,  0.2973, -0.0698, -0.3543],
         [-0.0132,  0.2990, -0.0689, -0.3490]]], grad_fn=<ViewBackward0>)

🎉 Você acabou de escrever a função mais importante da IA moderna.
```

> **O que observar na saída:**
> - **Transformação de formato `(2, 6, 3) → (2, 6, 4)`:** o módulo preservou o tamanho do lote (`2` frases) e o número de tokens (`6`), mas projetou cada token de `d_in = 3` para `d_out = 4` — resultado da concatenação das `2` cabeças independentes (`2 × head_dim = 2 × 2 = 4`) seguida da mistura linear em `out_proj`.
> - **Simetria exata entre os dois exemplos do lote:** como empilhamos duas cópias idênticas da mesma frase e configuramos `dropout = 0.0`, os blocos `saida[0]` e `saida[1]` são idênticos até a quarta casa decimal. Isso confirma que o lote é processado de forma independente ao longo da dimensão `b` (sem vazamento entre frases).
> - **Parâmetros treináveis vs. *buffer* da máscara:** nesta configuração (`d_in=3`, `d_out=4`, `qkv_bias=False`), o módulo possui `56` parâmetros aprendíveis registrados em `mha.parameters()` (`3 × (4 × 3) = 36` pesos em `W_query`, `W_key` e `W_value` + `4 × 4 + 4 = 20` pesos e viés em `out_proj`), enquanto a máscara `6 × 6` permanece isolada em `mha.buffers()`. A presença de `grad_fn=<ViewBackward0>` confirma que todo o fluxo segue diferenciável no *autograd* do PyTorch.
>
> **Por que isso importa:** a atenção multicabeças causal é o motor central de praticamente todos os LLMs modernos (como GPT, LLaMA, Claude e Gemini). Em um modelo real como o GPT-2 pequeno (`d_out = 768`, `num_heads = 12`, `head_dim = 64`), cabeças diferentes podem se especializar simultaneamente em sintaxe, referência pronominal, concordância e relações semânticas de longo alcance. Com `MultiHeadAttention` completo, temos agora o núcleo pronto para montar o **bloco Transformer** (com *LayerNorm*, *Feed-Forward* e conexões residuais) e a arquitetura completa do nosso LLM.

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `MultiHeadAttention` | Subclasse de `torch.nn.Module` que implementa a autoatenção causal multicabeças completa e reutilizável para modelos Transformer/GPT. |
| `MultiHeadAttention.__init__(...)` | Valida `d_out % num_heads == 0`, calcula `head_dim`, cria `W_query`, `W_key`, `W_value`, `out_proj` e `dropout`, e registra a máscara triangular superior `mask` com `register_buffer`. |
| `MultiHeadAttention.forward(x)` | Projeta `Q/K/V`, divide em `(b, heads, tokens, head_dim)`, aplica máscara causal com `-torch.inf`, calcula *softmax* escalado + *dropout*, reagrupa as cabeças com `.contiguous().view(...)` e aplica `out_proj`. |
| `criar_embeddings_exemplo(valores)` | Converte a lista de coordenadas manuais em um tensor `torch.float32` com formato `(6, 3)`. |
| `criar_lote_exemplo(entradas, tamanho_lote)` | Empilha cópias dos *embeddings* ao longo de `dim=0` com `torch.stack`, formando o lote `(2, 6, 3)`. |
| `criar_atencao_multicabecas(...)` | Fixa `torch.manual_seed(semente)` e instancia `MultiHeadAttention` com inicialização reproduzível dos pesos. |
| `exibir_resultados(lote, saida)` | Imprime os formatos de entrada e saída, os vetores de contexto `(2, 6, 4)` e a mensagem de marco. |
| `executar()` | Orquestra a criação do lote, instanciação de `MultiHeadAttention`, passagem direta `mha(lote)` e exibição dos resultados, retornando `(entradas, lote, mha, saida)`. |
