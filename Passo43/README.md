# Passo 43 — Divisão de Treino e Validação (90/10)

No **Passo 42**, condensamos as probabilidades dos tokens corretos em um único número diferenciável (**perda de entropia cruzada**), traduzimos esse erro para uma métrica legível (**perplexidade**) e liberamos da memória os `~650 MB` do modelo de demonstração de `163M` de parâmetros para abrir espaço para o treinamento real. Antes de montar os *DataLoaders* e iniciar o laço de treino, precisamos responder a uma pergunta essencial de aprendizado de máquina: **como saber se o modelo está realmente aprendendo padrões da língua ou apenas decorando o livro palavra por palavra?** Neste passo, fatiamos o texto limpo de *Alice's Adventures in Wonderland* na proporção **90/10 por caracteres** — os primeiros **`90%`** (`129.658` caracteres / `39.927` tokens BPE) formam o conjunto de **treino**, e os últimos **`10%`** (`14.407` caracteres / `4.419` tokens BPE) ficam retidos como conjunto de **validação** que o modelo nunca usará para atualizar seus pesos.

A ideia central combina três conceitos:

- **Separação entre treino e validação (*train/validation split*):** se avaliarmos o modelo apenas sobre o texto em que ele acabou de ajustar os pesos, uma rede grande pode simplesmente **memorizar** (*overfitting*) o livro inteiro e exibir perda próxima de zero sem aprender a generalizar. Manter `10%` do texto completamente fora das atualizações de gradiente permite comparar a **perda de treino** com a **perda de validação**: quando a perda de treino continua caindo enquanto a de validação começa a subir, temos o sinal objetivo de que o modelo passou a decorar.
- **Corte sequencial contíguo (`alice[:split_idx]` e `alice[split_idx:]`):** em vez de sortear caracteres ou linhas espalhadas pelo romance, fazemos um único corte limpo no índice `split_idx = int(0.90 * len(alice))`. Como um modelo de linguagem lê janelas contínuas de texto, separar um bloco final inteiro evita **vazamento de dados (*data leakage*)** entre janelas vizinhas — o modelo não recebe na fase de treino trechos imediatamente adjacentes às frases em que será avaliado na validação.
- **Inspeção em caracteres e em tokens BPE (`bpe.encode`):** embora o corte seja feito em caracteres, o modelo enxerga apenas **tokens BPE**. Contar explicitamente os tokens de cada fatia (`39.927` no treino e `4.419` na validação) garante antes mesmo de criar os *DataLoaders* que ambas as partições têm comprimento suficiente para comportar as janelas de contexto do treinamento (evitando falhar no `assert len(token_ids) > max_length` do `GPTDataset` visto no **Passo 16**).

---

## O que o script faz

O arquivo [`passo43.py`](./passo43.py) mantém a execução completamente autocontida (reaproveitando o carregamento/limpeza de *Alice* do **Passo 04** e o tokenizador BPE oficial do GPT-2 do **Passo 13**), realiza a divisão 90/10 por caracteres e contabiliza caracteres e tokens de cada conjunto, organizado em cinco etapas principais:

1. **Constantes e configuração (`DIRETORIO_BASE`, `URL_ALICE`, `ARQUIVO_ALICE`, `CODIFICACAO_BPE`, `PROPORCAO_TREINO`)**
   - Define o endereço e o nome do arquivo em cache de *Alice*, a codificação BPE `"gpt2"` (`50.257` tokens) e a fração `PROPORCAO_TREINO = 0.90` (`90%` treino / `10%` validação).

2. **Carregamento e limpeza do livro (`criar_contexto_ssl`, `baixar_livro`, `limpar_gutenberg`, `carregar_alice`)**
   - Procura `alice.txt` na pasta atual (`Passo43`) e, se não encontrar, reaproveita automaticamente o arquivo em cache de `../Passo42/alice.txt` até `../Passo04/alice.txt` (baixando do Projeto Gutenberg apenas se não existir em nenhum passo anterior).
   - Remove cabeçalhos, rodapés, avisos legais e sumário com `limpar_gutenberg`, produzindo exatamente a mesma string limpa de `144.065` caracteres usada nos passos anteriores.

3. **Tokenizador BPE e divisão 90/10 (`carregar_tokenizador`, `dividir_treino_validacao`)**
   - Carrega o tokenizador oficial do GPT-2 via `tiktoken.get_encoding("gpt2")`.
   - Calcula `indice_corte = int(proporcao_treino * len(texto))` (`129.658`) e fatia o livro em `dados_treino = texto[:indice_corte]` e `dados_validacao = texto[indice_corte:]`.

4. **Tokenização das fatias e exibição (`tokenizar_divisao`, `exibir_resultados`)**
   - Codifica `dados_treino` e `dados_validacao` separadamente com `tokenizador.encode(...)` e imprime as quatro métricas alinhadas: caracteres de treino, caracteres de validação, tokens de treino e tokens de validação.

5. **Orquestração (`executar`)**
   - Reproduz integralmente a célula do notebook original e retorna `(bpe, alice, dados_treino, dados_validacao, indice_corte, tokens_treino, tokens_validacao)` para facilitar o reuso nos próximos passos.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`tiktoken`** instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo43`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo43.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo43.py
```

### Saída esperada

```text
caracteres de treino:    129,658
caracteres de validação: 14,407
tokens de treino:        39,927
tokens de validação:     4,419
```

> **O que observar na saída:**
> - **Proporção exata em caracteres (`90,00%` / `10,00%`):** o texto limpo de *Alice* possui `144.065` caracteres no total (`129.658 + 14.407 = 144.065`). Como `int(0.90 * 144065) = 129658`, o conjunto de treino fica com `90,00%` dos caracteres e o de validação com os `10,00%` finais (correspondentes ao trecho final da narrativa, a partir do julgamento no Capítulo XI–XII).
> - **Proporção quase idêntica em tokens (`90,04%` / `9,96%`):** a densidade média do tokenizador BPE se mantém praticamente constante ao longo do livro — cerca de `3,25` caracteres por token no treino (`129.658 / 39.927`) e `3,26` caracteres por token na validação (`14.407 / 4.419`).
> - **Por que `39.927 + 4.419 = 44.346`, um token a mais do que os `44.345` do Passo 15:** o corte exato no caractere `129.658` cai no meio da palavra `"that"` (`"...ers of the court. (As tha"` `|` `"t is rather a hard word, ..."`). No livro inteiro, `' that'` forma um único token BPE; ao fatiar a string antes de tokenizar, a fronteira gera dois tokens separados nas pontas das fatias (`' tha'` no fim do treino e `'t'` no início da validação), acrescentando `+1` token no total — um efeito colateral minúsculo e totalmente inofensivo.
> - **Folga confortável para janelas de contexto na validação:** com **`4.419` tokens** reservados para validação, mesmo com uma janela de contexto de `256` tokens (como usaremos para treinar um GPT compacto de forma rápida) ou até `1.024` tokens, temos material suficiente para formar múltiplos exemplos e lotes de validação confiáveis.
>
> **Por que isso importa:** dividir o texto em treino (`90%`) e validação (`10%`) antes de construir os *DataLoaders* é a proteção básica que transforma o treinamento de um "teste cego" em um experimento científico mensurável. A partir do próximo passo, envolveremos `dados_treino` e `dados_validacao` em `train_loader` e `val_loader` usando o `GPTDataset` (**Passo 16**) para alimentar o modelo em lotes e acompanhar lado a lado a evolução da perda de treino e da perda de validação.

---

## Estrutura de funções

| Função | Responsabilidade |
| --- | --- |
| `criar_contexto_ssl()` | Cria contexto TLS usando os certificados nativos do sistema operacional (`truststore`) com fallback padrão (Passo 04). |
| `baixar_livro(url, caminho)` | Baixa o arquivo do livro uma única vez e guarda em cache no disco, pulando se já existir (Passo 04). |
| `limpar_gutenberg(texto_bruto)` | Remove avisos legais, cabeçalho, rodapé e sumário do Projeto Gutenberg, devolvendo apenas a história (Passo 04). |
| `carregar_alice(diretorio)` | Localiza (ou baixa) `alice.txt` reaproveitando passos anteriores (`Passo42` até `Passo04`) e devolve o texto limpo. |
| `carregar_tokenizador(codificacao)` | Carrega e retorna o tokenizador BPE oficial do GPT-2 (`50.257` tokens) via `tiktoken.get_encoding` (Passo 13). |
| `dividir_treino_validacao(texto, proporcao_treino)` | Calcula `indice_corte = int(proporcao_treino * len(texto))` e fatia `texto` em `(dados_treino, dados_validacao, indice_corte)`. |
| `tokenizar_divisao(dados_treino, dados_validacao, tokenizador)` | Codifica as fatias de treino e validação com `tokenizador.encode`, devolvendo `(tokens_treino, tokens_validacao)`. |
| `exibir_resultados(dados_treino, dados_validacao, tokens_treino, tokens_validacao)` | Exibe o total formatado de caracteres e de tokens BPE nas fatias de treino e de validação. |
| `executar(proporcao_treino, diretorio)` | Orquestra carregamento de *Alice* e do BPE, executa a divisão 90/10, contabiliza os tokens, exibe o resumo e retorna todos os artefatos produzidos. |
