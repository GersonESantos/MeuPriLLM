# Passo 31 — Configuração da Arquitetura GPT-2 124M (`GPT_CONFIG_124M`)

No **Passo 30**, concluímos a etapa de mecanismos de atenção construindo a classe pronta para produção `MultiHeadAttention`. A partir deste passo, iniciamos a montagem completa da **arquitetura GPT**: antes de empilhar blocos Transformer, normalizações e camadas *Feed-Forward*, definimos um **único dicionário de configuração — `GPT_CONFIG_124M`** — que reúne todas as dimensões e hiperparâmetros do **GPT-2 pequeno (124 milhões de parâmetros)**. Todas as classes construídas nos próximos passos lerão diretamente desse dicionário, garantindo que toda a arquitetura permaneça coerente e fácil de redimensionar.

A ideia central combina três conceitos:

- **Fonte única de verdade para a arquitetura (`GPT_CONFIG_124M`):** em vez de espalhar números mágicos (`50257`, `768`, `12`) por dezenas de camadas, concentramos todas as dimensões em um único dicionário passado no construtor de cada módulo. Alterar um número aqui — por exemplo, reduzir `emb_dim`, `n_heads` e `n_layers` para um experimento rápido em CPU ou escalar para o GPT-2 Medium/Large — atualiza toda a rede de uma só vez.
- **Conexão direta com tudo o que construímos nos Passos 01 a 30:** cada uma das sete chaves resume uma peça que já estudamos: `vocab_size = 50257` vem do tokenizador BPE do GPT-2 (**Passos 13 e 18**); `context_length = 1024` define o comprimento máximo da tabela de *embeddings* de posição (**Passo 18**) e da máscara causal (**Passo 30**); `emb_dim = 768` fixa a largura dos vetores internos; `n_heads = 12` define quantas cabeças operam em paralelo dentro de `MultiHeadAttention` (**Passo 30**); `n_layers = 12` indica quantos blocos Transformer serão empilhados; `drop_rate = 0.1` traz a taxa de *dropout* usada em produção (em contraste com o `0.5` didático do **Passo 29**); e `qkv_bias = False` mantém projeções lineares puras em `Q/K/V` inicialmente (depois mudaremos para `True` ao carregar pesos pré-treinados oficiais do GPT-2).
- **Invariante estrutural validada (`emb_dim % n_heads == 0`):** assim como `MultiHeadAttention` exige no **Passo 30**, a dimensão do *embedding* precisa ser divisível igualmente entre todas as cabeças de atenção — aqui, $768 / 12 = 64$ dimensões por cabeça (`head_dim = 64`). Validar essa e outras invariantes (chaves obrigatórias, inteiros positivos, `drop_rate` em `[0.0, 1.0)` e `qkv_bias` booleano) evita erros silenciosos ao criar variantes customizadas do modelo.

---

## O que o script faz

O arquivo [`passo31.py`](./passo31.py) formaliza o dicionário `GPT_CONFIG_124M` que servirá de base para toda a construção do modelo GPT nos próximos passos, organizado em quatro etapas principais:

1. **Definição das constantes de configuração (`CHAVES_OBRIGATORIAS`, `GPT_CONFIG_124M`)**
   - Declara a tupla `CHAVES_OBRIGATORIAS` com os sete hiperparâmetros esperados por todas as camadas da arquitetura.
   - Define `GPT_CONFIG_124M` com os valores padrão do GPT-2 pequeno (`vocab_size=50257`, `context_length=1024`, `emb_dim=768`, `n_heads=12`, `n_layers=12`, `drop_rate=0.1`, `qkv_bias=False`).

2. **Validação das invariantes arquiteturais (`validar_config_gpt`)**
   - Verifica se todas as chaves obrigatórias estão presentes, se as dimensões inteiras são estritamente positivas, se `emb_dim % n_heads == 0`, se `0.0 <= drop_rate < 1.0` e se `qkv_bias` é booleano.

3. **Obtenção segura de cópia da configuração (`obter_config_gpt`)**
   - Retorna uma cópia rasa de `GPT_CONFIG_124M` (evitando mutações acidentais na constante global), aceitando um dicionário opcional `sobrescrever` para criar configurações reduzidas ou alternativas já validadas.

4. **Exibição alinhada e orquestração (`exibir_config_gpt`, `executar`)**
   - Imprime cada par `(chave, valor)` alinhado em colunas (`  {chave:<16} {valor}`) exatamente como na célula de referência e retorna o dicionário `config` validado para eventual reutilização ou inspeção interativa.

---

## Pré-requisitos

- **Python 3.8+** (usa apenas a biblioteca padrão do Python; compatível com o ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo31`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo31.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo31.py
```

### Saída esperada

```text
  vocab_size       50257
  context_length   1024
  emb_dim          768
  n_heads          12
  n_layers         12
  drop_rate        0.1
  qkv_bias         False
```

> **O que observar na saída:**
> - **Cada cabeça recebe `64` dimensões (`768 / 12 = 64`):** embora `emb_dim` seja `768`, cada uma das `12` cabeças de `MultiHeadAttention` trabalha em um subespaço próprio de `64` números — permitindo que os `12` blocos empilhados (`n_layers = 12`) acumulem `144` cabeças especializadas ao longo da profundidade da rede.
> - **`drop_rate = 0.1` vs. `0.5` do Passo 29:** no Passo 29 usamos `0.5` apenas para tornar os zeros e o fator `2x` óbvios na matriz `6 × 6`; na configuração real do GPT-2, `0.1` regulariza o treinamento sem destruir informação em excesso durante o fluxo pelos `12` blocos.
> - **`qkv_bias = False` agora, `True` depois:** omitir termos de viés nas projeções `Q`, `K` e `V` simplifica o código e segue a prática moderna (como no LLaMA e no PaLM). Quando carregarmos os pesos pré-treinados originais da OpenAI mais adiante, bastará trocar `qkv_bias` para `True` neste único dicionário para espelhar fielmente o GPT-2 oficial.
>
> **Por que isso importa:** esses sete números determinam sozinhos toda a contagem de parâmetros (~124 milhões, ou ~163 milhões antes de compartilhar os pesos entre a tabela de *embeddings* e a cabeça de saída) e a geometria de cada tensor dentro do LLM. Com `GPT_CONFIG_124M` definido, estamos prontos para construir nos próximos passos os demais blocos da arquitetura GPT: ***Layer Normalization***, ativação **GELU**, camada ***Feed-Forward***, conexões residuais, o **`TransformerBlock`** e, finalmente, o **`GPTModel`** completo.

---

## Estrutura de funções

| Função | Responsabilidade |
| --- | --- |
| `validar_config_gpt(config)` | Garante presença das sete chaves obrigatórias, tipos/faixas válidos e divisibilidade exata `emb_dim % n_heads == 0`. |
| `obter_config_gpt(sobrescrever)` | Retorna uma cópia validada de `GPT_CONFIG_124M`, permitindo sobrescrever parâmetros pontuais sem alterar a constante global. |
| `exibir_config_gpt(config)` | Imprime cada chave e valor do dicionário de configuração em formato tabular alinhado. |
| `executar()` | Orquestra o carregamento, a validação e a exibição de `GPT_CONFIG_124M`, retornando o dicionário validado. |
