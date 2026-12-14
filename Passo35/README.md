# Passo 35 — Rede *Feed-Forward* (`FeedForward`)

No **Passo 34**, implementamos a função de ativação não linear `GELU(nn.Module)` com a aproximação via `tanh` adotada no GPT-2. Agora encaixamos essa ativação dentro da próxima peça essencial de cada bloco Transformer do nosso modelo GPT (configurado no **Passo 31**): a **rede *Feed-Forward* por posição (`FeedForward(nn.Module)`)**. Neste passo, construímos o módulo reutilizável `Linear (expande 4×) -> GELU -> Linear (contrai 4×)`, validamos que o formato do tensor de entrada é preservado integralmente (`(2, 3, 768) -> (2, 3, 768)`) e contabilizamos quantos parâmetros treináveis vivem em um único bloco *Feed-Forward*.

A ideia central combina três conceitos:

- **Expansão `4×`, não linearidade `GELU` e contração (`768 -> 3072 -> 768`):** em vez de aplicar uma única projeção linear, a `FeedForward` primeiro projeta cada vetor de token de `emb_dim = 768` para uma camada oculta `4` vezes mais larga (`4 * 768 = 3.072`), aplica a ativação suave `GELU()` para combinar recursos de maneira não linear e depois projeta o resultado de volta para `768`. Essa expansão temporária funciona como uma "mesa de trabalho" mais ampla onde o modelo consegue recombinar padrões ricos antes de comprimi-los novamente na largura padrão do fluxo residual.
- **Processamento independente por posição (*position-wise*) e formato preservado:** enquanto `MultiHeadAttention` (**Passo 30**) mistura informações *entre* tokens ao longo da sequência, `FeedForward` atua **separadamente sobre cada token** ao longo do último eixo (`nn.Linear` aplica a mesma transformação a cada posição `(b, t, :)`). Como entrada e saída compartilham exatamente o mesmo formato `(batch, num_tokens, emb_dim)`, o módulo pode ser conectado diretamente a somas residuais (`x + ffn(ln(x))`) e empilhado `12` vezes sem qualquer ajuste dimensional.
- **Onde concentra-se a maior parte dos parâmetros dos blocos Transformer:** embora a atenção receba a maior parte dos holofotes, um único bloco `FeedForward` do GPT-2 pequeno possui **`4.722.432` parâmetros** — praticamente o **dobro** de uma camada `MultiHeadAttention` (`~2,36M` com `qkv_bias=False`). Nos `12` blocos empilhados do GPT-2 (`n_layers = 12`), apenas as redes *Feed-Forward* somam `56.669.184` parâmetros, formando grande parte da capacidade de "memória" e transformação de conhecimento do modelo.

---

## O que o script faz

O arquivo [`passo35.py`](./passo35.py) mantém a execução completamente autocontida (reaproveitando `GPT_CONFIG_124M` do **Passo 31** e `GELU` do **Passo 34**) e implementa e valida o módulo `FeedForward`, organizado em seis etapas principais:

1. **Configuração e constantes (`GPT_CONFIG_124M`, `FATOR_EXPANSAO`, `TAMANHO_LOTE`, `NUM_TOKENS`)**
   - Reaproveita o dicionário `GPT_CONFIG_124M` (`emb_dim = 768`) e define `FATOR_EXPANSAO = 4`, `TAMANHO_LOTE = 2` e `NUM_TOKENS = 3` para o teste de formato e contagem de parâmetros.

2. **Função de ativação `GELU(nn.Module)`**
   - Reutiliza exatamente a aproximação via `tanh` do **Passo 34** (`0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`), inserida no meio do `nn.Sequential` da `FeedForward`.

3. **Definição da classe `FeedForward(nn.Module)`**
   - Em `__init__(self, cfg, fator_expansao=4)`, lê `emb_dim = cfg["emb_dim"]`, calcula `dim_oculta = fator_expansao * emb_dim` (`3072`) e monta `self.layers = nn.Sequential(nn.Linear(768, 3072), GELU(), nn.Linear(3072, 768))`.
   - Em `forward(self, x)`, encaminha o tensor `(b, tokens, 768)` diretamente por `self.layers(x)`, devolvendo um tensor de formato idêntico `(b, tokens, 768)`.

4. **Instanciação e geração do lote de teste (`criar_feed_forward`, `criar_entrada_exemplo`)**
   - Instancia `ffn = FeedForward(GPT_CONFIG_124M)` e gera `entrada = torch.rand(2, 3, 768)` (lote com `2` sequências de `3` tokens e `768` dimensões por token).

5. **Contagem de parâmetros e exibição dos resultados (`contar_parametros`, `exibir_resultados`)**
   - Soma `p.numel()` para todos os tensores em `ffn.parameters()` e imprime lado a lado os formatos de entrada e saída (confirmando a preservação) seguidos do total de parâmetros formatado com separador de milhares.

6. **Orquestração (`executar`)**
   - Conecta todas as etapas, executa a passagem direta `saida = ffn(entrada)`, exibe o resumo no terminal e retorna `(config, ffn, entrada, saida)` para eventual reutilização ou inspeção interativa.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`torch`** (PyTorch) instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo35`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo35.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo35.py
```

### Saída esperada

```text
entrada: (2, 3, 768)  -> saída: (2, 3, 768)  (formato preservado)
parâmetros em UM bloco feed-forward: 4,722,432
```

> **O que observar na saída:**
> - **Formato preservado (`(2, 3, 768) -> (2, 3, 768)`):** internamente, o tensor passa por `(2, 3, 768) -> (2, 3, 3072) -> (2, 3, 3072) -> (2, 3, 768)`. Como as dimensões de entrada e saída coincidem exatamente, a `FeedForward` funciona como um bloco modular que preserva o contrato `(b, tokens, emb_dim)` em qualquer profundidade da rede — permitindo somar diretamente a saída à entrada na conexão residual.
> - **De onde vêm exatamente os `4.722.432` parâmetros:** `nn.Linear` cria por padrão uma matriz de pesos e um vetor de viés (`bias=True`). Assim:
>   - `layers[0]` (`Linear(768, 3072)`): $768 \times 3.072 + 3.072 = 2.359.296 + 3.072 = 2.362.368$ parâmetros;
>   - `layers[1]` (`GELU()`): $0$ parâmetros treináveis;
>   - `layers[2]` (`Linear(3072, 768)`): $3.072 \times 768 + 768 = 2.359.296 + 768 = 2.360.064$ parâmetros;
>   - **Total em 1 bloco:** $2.362.368 + 2.360.064 = 4.722.432$ parâmetros.
> - **Peso arquitetural no GPT-2 pequeno (`12` camadas):** em um único `TransformerBlock` com `qkv_bias=False`, a `MultiHeadAttention` tem `2.360.064` parâmetros e as duas `LayerNorm` somam `3.072` parâmetros; logo, a `FeedForward` (`4.722.432`) responde por aproximadamente **`66,7%` (dois terços) de cada bloco Transformer** e por **`56.669.184` parâmetros** somados nas `12` camadas do modelo.
>
> **Por que isso importa:** dentro de cada bloco Transformer existe uma divisão clara de tarefas: a **atenção multicabeças (`MultiHeadAttention`, Passo 30)** faz os tokens *conversarem entre si* para reunir contexto relevante, enquanto a **rede *Feed-Forward* (`FeedForward`, Passo 35)** faz cada token *pensar individualmente* sobre a informação que acabou de coletar, explorando um espaço `4×` maior com a não linearidade da `GELU` (**Passo 34**). Com `MultiHeadAttention`, `GPT_CONFIG_124M`, `LayerNorm`, `GELU` e `FeedForward` todos prontos, falta apenas entender as **conexões residuais (*shortcut connections*)** para juntar todas as peças no `TransformerBlock` completo.

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `GELU` | Subclasse de `torch.nn.Module` (Passo 34) que aplica a aproximação via `tanh` da função de ativação GELU elemento a elemento. |
| `FeedForward` | Subclasse de `torch.nn.Module` que implementa a rede *Feed-Forward* do GPT-2: expansão linear `4×`, ativação `GELU` e contração linear de volta a `emb_dim`. |
| `FeedForward.__init__(cfg, fator_expansao)` | Lê `cfg["emb_dim"]` e registra `self.layers` como `nn.Sequential(nn.Linear(emb_dim, 4 * emb_dim), GELU(), nn.Linear(4 * emb_dim, emb_dim))`. |
| `FeedForward.forward(x)` | Passa o tensor `(b, tokens, emb_dim)` por `self.layers`, retornando o mesmo formato `(b, tokens, emb_dim)`. |
| `criar_feed_forward(cfg, fator_expansao, semente)` | Instancia `FeedForward` a partir da configuração fornecida (com suporte opcional a semente reproduzível). |
| `criar_entrada_exemplo(tamanho_lote, num_tokens, emb_dim, semente)` | Gera o tensor aleatório de demonstração `(2, 3, 768)` via `torch.rand`. |
| `contar_parametros(modulo)` | Soma `p.numel()` sobre todos os parâmetros treináveis do módulo informado. |
| `exibir_resultados(entrada, saida, ffn)` | Imprime os formatos de entrada/saída (confirmando preservação) e o total de parâmetros do bloco *Feed-Forward*. |
| `executar(cfg, semente)` | Orquestra a criação do módulo, a passagem direta sobre `(2, 3, 768)` e a exibição dos resultados, retornando `(config, ffn, entrada, saida)`. |
