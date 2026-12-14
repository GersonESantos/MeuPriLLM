# Passo 17 — Tabela de Embeddings (`torch.nn.Embedding`)

No **Passo 16**, construímos `GPTDataset` e `criar_dataloader` para fatiar o livro em *batches* de IDs inteiros no formato `(batch_size, max_length)`. Porém, redes neurais não operam diretamente sobre índices arbitrários como `3` ou `21478` — elas precisam de **vetores contínuos de números reais**. Neste passo, damos o primeiro passo para entender os ***embeddings*** criando uma tabela mínima com **`torch.nn.Embedding`** (`6` tokens × `3` números cada) e observando o que essa camada realmente faz por baixo dos panos.

A ideia central combina três conceitos:

- **Embedding é uma tabela de consulta (*lookup table*):** `torch.nn.Embedding(num_embeddings=6, embedding_dim=3)` armazena uma matriz treinável de `6` linhas por `3` colunas. Passar o token `3` não executa nenhuma matemática misteriosa — significa literalmente **"me devolva a linha 3 da tabela"**.
- **Pesos aleatórios antes do treinamento:** inicialmente os números da tabela são valores aleatórios amostrados pelo PyTorch (fixados aqui com `torch.manual_seed(123)` para reprodutibilidade). É o **treinamento** — ajustando esses pesos via retropropagação — que faz tokens com significados e usos parecidos acabarem com vetores próximos.
- **Consultas vetorizadas em lote:** passar vários IDs de uma só vez (`[2, 3, 5, 1]`) devolve diretamente uma matriz `(4, 3)` com uma linha por ID, preservando exatamente a ordem solicitada — a mesma operação usada em escala real para converter *batches* inteiros de texto em tensores prontos para o Transformer.

---

## O que o script faz

O arquivo [`passo17.py`](./passo17.py) demonstra a operação de *embedding* de forma isolada e reprodutível em três etapas principais:

1. **Criação da tabela de embeddings (`criar_tabela_embedding`)**
   - Fixa a semente aleatória com `torch.manual_seed(123)` para que os números iniciais sejam idênticos em toda execução.
   - Instancia `torch.nn.Embedding(num_embeddings=6, embedding_dim=3)`, criando uma matriz `6 × 3` de parâmetros treináveis acessível em `.weight`.

2. **Consulta individual e consulta em lote (`consultar_embeddings`)**
   - Converte listas de IDs inteiros em tensores `torch.long` (`torch.tensor(token_ids, dtype=torch.long)`).
   - Consulta a camada `torch.nn.Embedding` tanto para um único token (`[3]`, devolvendo formato `(1, 3)`) quanto para vários tokens simultaneamente (`[2, 3, 5, 1]`, devolvendo formato `(4, 3)`).

3. **Inspeção visual dos resultados (`executar`)**
   - Imprime a tabela completa (`pequeno_embedding.weight.data`), o vetor recuperado para o token `3` (evidenciando que é idêntico à linha `3` da tabela) e o bloco de vetores para `[2, 3, 5, 1]`.
   - Retorna `(pequeno_embedding, vetor_unico, vetores_lote)` para eventual reutilização ou inspeção interativa.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`torch`** (PyTorch) instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo17`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo17.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo17.py
```

### Saída esperada

```text
A tabela de consulta completa (6 x 3):
 tensor([[ 0.3374, -0.1778, -0.1690],
        [ 0.9178,  1.5810,  1.3010],
        [ 1.2753, -0.2010, -0.1606],
        [-0.4015,  0.9666, -1.1481],
        [-1.1589,  0.3255, -0.6315],
        [-2.8400, -0.7849, -1.4096]]) 

Token 3 vira: tensor([[-0.4015,  0.9666, -1.1481]])
...que é exatamente a linha 3 da tabela. Essa é toda a operação.

Vários de uma vez [2, 3, 5, 1]:
 tensor([[ 1.2753, -0.2010, -0.1606],
        [-0.4015,  0.9666, -1.1481],
        [-2.8400, -0.7849, -1.4096],
        [ 0.9178,  1.5810,  1.3010]])
```

> **O que observar na saída:**
> - **Indexação a partir de zero (linha `3` = quarta linha):** na tabela `6 × 3`, as linhas têm índices `0, 1, 2, 3, 4, 5`. Ao consultar o token `3`, o resultado `[-0.4015, 0.9666, -1.1481]` corresponde exatamente à linha de índice `3`.
> - **Consulta em lote preserva a ordem dos IDs:** ao passar `[2, 3, 5, 1]`, o PyTorch empilha respectivamente as linhas `2`, `3`, `5` e `1` da tabela original, produzindo um tensor de formato `(4, 3)`.
> - **Por que usamos `.data` na impressão:** os pesos de `torch.nn.Embedding` têm `requires_grad=True` porque serão atualizados durante o treinamento; acessar `.data` imprime apenas os valores numéricos de forma limpa.
>
> **Por que isso importa:** em um GPT-2 real, a ideia é idêntica — apenas em escala maior. Em vez de `6 × 3`, a tabela tem `50.257` linhas (uma para cada token do vocabulário BPE) por `768` colunas (dimensão do vetor no GPT-2 Small). Somando esses *embeddings* de token aos *embeddings* de posição, obtemos a representação de entrada completa que alimentará as camadas de atenção nos próximos passos.

---

## Estrutura de funções

| Função | Responsabilidade |
| --- | --- |
| `criar_tabela_embedding(num_tokens, dimensao_embedding, semente)` | Fixa a semente aleatória (quando informada) e instancia a camada `torch.nn.Embedding(num_tokens, dimensao_embedding)`. |
| `consultar_embeddings(tabela_embedding, token_ids)` | Converte a lista de IDs em tensor `torch.long` e retorna as linhas correspondentes da tabela de embeddings. |
| `executar()` | Orquestra a criação da tabela `6 × 3`, exibe os pesos completos e demonstra consultas de um único token e de vários tokens em lote. |
