# Passo 18 — Embeddings de Token + Embeddings de Posição

No **Passo 16**, construímos `GPTDataset` e `criar_dataloader` para entregar *batches* de IDs inteiros extraídos de *Alice's Adventures in Wonderland*; no **Passo 17**, vimos em escala reduzida (`6 × 3`) que `torch.nn.Embedding` é uma tabela de consulta treinável. Neste passo, unimos as duas peças na **escala do vocabulário real do GPT-2** (`50.257` tokens) e somamos os ***embeddings* de posição** para montar exatamente o tensor 3D que entra nas camadas de atenção de um Transformer.

A ideia central combina três conceitos:

- **Tabela de *embeddings* de token (`50.257 × 256`):** `torch.nn.Embedding(50257, 256)` associa cada ID do vocabulário BPE do GPT-2 a um vetor contínuo de `256` números. Um *batch* de entrada com formato `(8, 4)` (8 sequências × 4 tokens) é convertido diretamente em `(8, 4, 256)`.
- **Tabela de *embeddings* de posição (`4 × 256`):** diferentemente de redes recorrentes, a autoatenção processa todos os tokens em paralelo e não distingue ordem por conta própria (*"o gato viu o rato"* e *"o rato viu o gato"* teriam o mesmo conjunto de vetores). Para ensinar ordem ao modelo, criamos uma segunda tabela `torch.nn.Embedding(4, 256)` — uma linha treinável para cada posição `0, 1, 2, 3` da janela de contexto (consultada com `torch.arange(4)`).
- **Soma com *broadcasting* no PyTorch (`(8, 4, 256) + (4, 256)`):** o PyTorch replica automaticamente a matriz de posições `(4, 256)` ao longo das `8` sequências do *batch* sem copiar memória desnecessariamente. Assim, todas as sequências compartilham os mesmos vetores de posição, produzindo o tensor final `embeddings_entrada` com formato **`(8, 4, 256)`** — a entrada exata que alimenta o modelo GPT.

---

## O que o script faz

O arquivo [`passo18.py`](./passo18.py) reaproveita o carregamento de *Alice*, o tokenizador BPE e o `DataLoader` dos passos anteriores e executa quatro etapas principais:

1. **Carregamento do livro e geração do *batch* (`carregar_alice`, `GPTDataset`, `criar_dataloader`)**
   - Procura `alice.txt` na pasta atual (`Passo18`) e, se não encontrar, reaproveita automaticamente o cache de `../Passo17/alice.txt` até `../Passo04/alice.txt` (baixando do Projeto Gutenberg apenas se necessário).
   - Monta um `DataLoader` com `batch_size=8`, `max_length=4`, `stride=4` e `shuffle=False`, extraindo o primeiro *batch* `entradas` com formato `(8, 4)`.

2. **Criação das duas tabelas de *embeddings* (`criar_camadas_embedding`)**
   - Instancia `camada_embedding_token = torch.nn.Embedding(50257, 256)` para mapear qualquer token do vocabulário real do GPT-2 para `256` dimensões.
   - Instancia `camada_embedding_posicao = torch.nn.Embedding(4, 256)` para atribuir um vetor treinável a cada posição da janela de contexto.

3. **Combinação de *embeddings* de token e de posição (`combinar_embeddings`)**
   - Consulta `camada_embedding_token(entradas)`, produzindo `(8, 4, 256)`.
   - Gera os índices de posição `[0, 1, 2, 3]` com `torch.arange(comprimento_sequencia, device=entradas.device)` e consulta `camada_embedding_posicao(posicoes)`, produzindo `(4, 256)`.
   - Soma `embeddings_token + embeddings_posicao`, resultando em `embeddings_entrada` de formato `(8, 4, 256)` via *broadcasting*.

4. **Inspeção dos formatos em cada estágio (`executar`)**
   - Imprime os *shapes* lado a lado de `entradas`, `embeddings_token`, `embeddings_posicao` e `embeddings_entrada`, retornando `(entradas, embeddings_token, embeddings_posicao, embeddings_entrada)`.

---

## Pré-requisitos

- **Python 3.8+** com as bibliotecas **`torch`** (PyTorch) e **`tiktoken`** instaladas (ambas já configuradas no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo18`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo18.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo18.py
```

### Saída esperada

```text
IDs dos tokens      (8, 4)   8 sequências x 4 tokens
Embeddings de token (8, 4, 256)   ...cada token -> 256 números
Embeddings posição  (4, 256)   ...um por posição, compartilhado pelas 8
Embeddings entrada  (8, 4, 256)   <- é isto que entra no modelo
```

> **O que observar na saída:**
> - **Expansão de 2D para 3D:** o *batch* começa como uma matriz 2D de inteiros `(8, 4)` (`batch_size × max_length`). Após passar pela tabela de *embeddings* de token, ganha a dimensão de características (`256`), virando o tensor 3D `(8, 4, 256)`.
> - **Vetor de posição compartilhado pelo *batch*:** `embeddings_posicao` tem formato `(4, 256)` — apenas um vetor por posição da janela, independentemente do tamanho do *batch*. Ao somar `(8, 4, 256) + (4, 256)`, o *broadcasting* adiciona o vetor da posição `0` ao primeiro token de cada uma das 8 sequências, o vetor da posição `1` ao segundo token, e assim por diante.
> - **Soma em vez de concatenação:** somar os dois vetores mantém a dimensão em `256` (sem dobrar o tamanho da representação) e permite que o modelo aprenda a codificar tanto *"qual é o token"* quanto *"onde ele está na frase"* no mesmo espaço vetorial.
>
> **Por que isso importa:** este passo conclui toda a etapa de preparação de dados (texto bruto → tokens BPE → janelas deslizantes em *batches* → tensores `(batch_size, max_length, embedding_dim)`). A partir daqui, esse tensor `(8, 4, 256)` já está no formato exato exigido pelos blocos de **autoatenção** (*self-attention*) que construiremos nos próximos passos.

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `criar_contexto_ssl()` | Cria contexto TLS usando os certificados nativos do SO (`truststore`) com fallback padrão. |
| `baixar_livro(url, caminho)` | Baixa o arquivo do livro uma única vez e guarda em disco. |
| `limpar_gutenberg(texto_bruto)` | Remove avisos legais, cabeçalho, rodapé e sumário do Projeto Gutenberg. |
| `carregar_alice(diretorio)` | Localiza (ou baixa) `alice.txt` reaproveitando passos anteriores e devolve o texto limpo. |
| `carregar_tokenizador(codificacao)` | Carrega e retorna o tokenizador BPE do GPT-2 via `tiktoken.get_encoding`. |
| `GPTDataset` | Subclasse de `torch.utils.data.Dataset` que fatia o texto em janelas deslizantes de pares `(entrada, alvo)`. |
| `GPTDataset.__init__(texto, tokenizador, max_length, stride)` | Codifica o texto em IDs e pré-constrói as listas de tensores `input_ids` e `target_ids` avançando de `stride` em `stride`. |
| `GPTDataset.__len__()` | Retorna o número total de janelas disponíveis no dataset. |
| `GPTDataset.__getitem__(idx)` | Retorna o par de tensores `(entrada, alvo)` da janela de índice `idx`. |
| `criar_dataloader(...)` | Instancia `GPTDataset` sobre o texto e devolve um `DataLoader` do PyTorch configurado com `batch_size`, `max_length`, `stride`, `shuffle`, `drop_last` e `num_workers`. |
| `criar_camadas_embedding(tamanho_vocabulario, dimensao_embedding, comprimento_maximo)` | Instancia as camadas `torch.nn.Embedding` para os tokens (`50.257 × 256`) e para as posições (`4 × 256`). |
| `combinar_embeddings(entradas, camada_embedding_token, camada_embedding_posicao)` | Calcula `embeddings_token`, `embeddings_posicao` e soma ambos via *broadcasting* para gerar `embeddings_entrada`. |
| `executar()` | Orquestra o carregamento de *Alice*, a criação das tabelas de *embeddings*, a leitura de um *batch* e a exibição dos formatos em cada etapa. |
