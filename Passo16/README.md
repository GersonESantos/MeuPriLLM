# Passo 16 — Dataset e DataLoader do PyTorch com Janela Deslizante

No **Passo 15**, tokenizamos o livro inteiro de *Alice's Adventures in Wonderland* com o BPE do GPT-2 (`44.345` tokens) e demonstramos manualmente o jogo de **prever o próximo token** em uma janela pequena. Neste passo, transformamos essa ideia na infraestrutura padrão usada por praticamente todo código de treinamento em **PyTorch**: um **`Dataset`** (`GPTDataset`) e um **`DataLoader`** (`criar_dataloader`).

A ideia central combina três conceitos:

- **`GPTDataset` (`torch.utils.data.Dataset`):** fatia a sequência contínua de tokens do livro em centenas ou milhares de pares `(entrada, alvo)` usando uma **janela deslizante** (*sliding window*). Cada entrada tem comprimento `max_length` e o alvo correspondente é o mesmo trecho deslocado **1 token adiante**.
- **Controle da janela (`max_length` e `stride`):** `max_length` define quantos tokens o modelo enxerga de uma vez (tamanho do contexto), enquanto `stride` define de quantos em quantos tokens a janela avança. Com `stride == max_length`, as janelas ficam lado a lado sem sobreposição; com `stride < max_length`, há sobreposição e surgem mais exemplos de treino.
- **`DataLoader` (`criar_dataloader`):** recebe o `GPTDataset` e entrega tensores agrupados em ***batches*** no formato `(batch_size, max_length)`, com suporte a embaralhamento a cada época (`shuffle=True`) e descarte de um último *batch* incompleto (`drop_last=True`).

---

## O que o script faz

O arquivo [`passo16.py`](./passo16.py) reaproveita o carregamento de *Alice* e o tokenizador BPE do GPT-2 dos passos anteriores e executa quatro etapas principais:

1. **Carregamento e limpeza do texto (`carregar_alice`)**
   - Procura `alice.txt` na pasta atual (`Passo16`) e, se não encontrar, reaproveita automaticamente o arquivo em cache de `../Passo15/alice.txt` até `../Passo04/alice.txt`.
   - Caso não exista em nenhum desses locais, baixa o livro diretamente do Projeto Gutenberg (usando certificados nativos do sistema operacional via `truststore`, quando disponível) e salva em cache.
   - Remove cabeçalhos, rodapés, avisos legais e sumário com `limpar_gutenberg`.

2. **Construção do `GPTDataset` com janela deslizante**
   - Herda de `torch.utils.data.Dataset` e implementa os três métodos exigidos pelo PyTorch:
     - `__init__`: codifica o texto com o tokenizador BPE (permitindo `<|endoftext|>`), valida se o texto é maior que `max_length` e percorre `range(0, len(token_ids) - max_length, stride)` armazenando tensores 1D em `self.input_ids` e `self.target_ids`;
     - `__len__`: informa quantas janelas existem no dataset;
     - `__getitem__`: devolve o par `(input_ids[idx], target_ids[idx])` para qualquer índice solicitado pelo `DataLoader`.

3. **Criação do `DataLoader` (`criar_dataloader`)**
   - Instancia o `GPTDataset` (usando o tokenizador BPE do GPT-2 por padrão) e o envolve em um `torch.utils.data.DataLoader` configurável por `batch_size`, `max_length`, `stride`, `shuffle`, `drop_last` e `num_workers`.

4. **Inspeção do primeiro *batch* (`executar`)**
   - Monta um `loader` sobre *Alice* com `batch_size=4`, `max_length=8`, `stride=8` e `shuffle=False` (janelas contíguas, sem sobreposição e em ordem sequencial).
   - Extrai o primeiro *batch* com `next(iter(loader))`, imprime o formato `(4, 8)`, os tensores completos de entradas e alvos, e decodifica a linha 0 de volta para texto via `bpe.decode(...)`, retornando `(bpe, loader, entradas, alvos)`.

---

## Pré-requisitos

- **Python 3.8+** com as bibliotecas **`torch`** (PyTorch) e **`tiktoken`** instaladas (ambas já configuradas no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo16`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo16.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo16.py
```

### Saída esperada

```text
Formato das entradas: (4, 8)  = (batch_size, max_length)
Entradas (4 sequências de 8 tokens):
 tensor([[   58, 21478, 44027,    60,   198,   198, 44484,   447],
        [  247,    82, 15640,   287, 42713,   198,   198,  1525],
        [10174, 21298,   198,   198, 10970, 49775,  1677, 22125],
        [ 5883,   376,    52,  5639,    49,  5883, 39219,   513]]) 

Alvos (os mesmos tokens, deslocados uma posição para a esquerda):
 tensor([[21478, 44027,    60,   198,   198, 44484,   447,   247],
        [   82, 15640,   287, 42713,   198,   198,  1525, 10174],
        [21298,   198,   198, 10970, 49775,  1677, 22125,  5883],
        [  376,    52,  5639,    49,  5883, 39219,   513,    13]]) 

Linha 0 como texto:
  entrada: '[Illustration]\n\nAlice'
  alvo   : 'Illustration]\n\nAlice’'
```

> **O que observar na saída:**
> - **Formato `(4, 8)`:** cada *batch* é uma matriz 2D com `4` sequências empilhadas (`batch_size = 4`), cada uma com `8` IDs de tokens (`max_length = 8`).
> - **Deslocamento exato de 1 token:** compare a linha 0 das entradas (`[58, 21478, 44027, 60, 198, 198, 44484, 447]`) com a linha 0 dos alvos (`[21478, 44027, 60, 198, 198, 44484, 447, 247]`). Cada posição `j` de `alvos` contém exatamente o próximo token que o modelo deve prever após ver `entradas[:j+1]`.
> - **Continuidade sem sobreposição (`stride == max_length == 8`):** o último token do alvo da linha 0 (`247`) é exatamente o primeiro token da entrada da linha 1 (`247`), mostrando que as janelas ladrilham o livro sem pular nem repetir blocos.
> - **Detalhe real do BPE no caractere ``:** o apóstrofo tipográfico `’` (*Alice’s*) ocupa mais de um byte em UTF-8 e foi dividido pelo BPE do GPT-2 em dois tokens (`447` e `247`). Como a janela de entrada corta exatamente após `447`, o byte final fica incompleto e aparece como ``; na janela de alvo, o token `247` entra no final e recompõe o caractere completo `'’'`.
>
> **Por que isso importa:** um único *batch* `(4, 8)` já contém **32 tarefas simultâneas** de previsão do próximo token que a GPU processa em paralelo em uma única passagem (*forward pass*). Com `GPTDataset` e `criar_dataloader` prontos, temos o duto completo de entrada de dados que alimentará os *embeddings* e o modelo GPT nos próximos passos.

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
| `executar()` | Orquestra carregamento do livro, criação do `DataLoader` e inspeção do primeiro *batch* em tensores e texto decodificado. |
