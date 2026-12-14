# Passo 24 — Mapa de Calor (Heatmap) da Matriz de Atenção

No **Passo 23**, calculamos de forma vetorizada a matriz `(6, 6)` de pesos de atenção para todos os seis tokens da frase *"the mad hatter poured more tea"* e imprimimos os números em formato tabular no terminal. Neste passo, criamos a função visual reutilizável **`plotar_atencao()`** (equivalente a `plot_attention()` no notebook) para transformar qualquer matriz de atenção em um **mapa de calor (*heatmap*)** com `matplotlib` — e desenhamos o nosso primeiro mapa (*"Atenção, sem pesos aprendidos"*).

A ideia central combina três conceitos:

- **Leitura visual imediata (`linhas` × `colunas`):** cada linha representa o token que está olhando (`token`) e cada coluna representa o token observado (`prestando atenção EM`). A paleta quente `YlOrBr` (de `0` até `w.max()`) destaca de imediato onde a atenção se concentra, enquanto o número formatado com `2` casas decimais dentro de cada célula troca automaticamente entre texto preto e branco (acima de `60%` do máximo) para preservar o contraste.
- **Conversão segura de tensor PyTorch para NumPy (`pesos.detach().cpu().numpy()`):** o `matplotlib` espera um array NumPy na CPU, não um tensor PyTorch ligado ao grafo de gradientes. Encadear `.detach()` (descarta rastreamento de gradiente), `.cpu()` (traz da GPU para a memória principal) e `.numpy()` (converte em array comum) garante que a mesma função continue funcionando quando os pesos vierem de um modelo sendo treinado na GPU.
- **Função preparada para reutilização (`ax=None` e `if w[i, j] > 0`):** receber um eixo opcional `ax` permite chamar `plotar_atencao()` tanto sozinho (criando uma nova figura) quanto dentro de grades com vários gráficos lado a lado (por exemplo, comparando múltiplas cabeças de atenção). Já a condição `w[i, j] > 0` evita poluir o gráfico com `0.00` quando introduzirmos a máscara causal nos próximos passos.

---

## O que o script faz

O arquivo [`passo24.py`](./passo24.py) reaproveita os *embeddings* manuais do **Passo 19** e o cálculo matricial dos pesos de atenção do **Passo 23**, adicionando a camada de visualização reutilizável em seis etapas principais:

1. **Construção dos *embeddings* e cálculo dos pesos (`criar_embeddings_exemplo`, `calcular_pontuacoes_atencao`, `calcular_pesos_atencao`)**
   - Monta o tensor `entradas` (`(6, 3)`), calcula todas as pontuações de atenção via `entradas @ entradas.T` (`(6, 6)`) e normaliza cada linha com `torch.softmax(pontuacoes, dim=-1)`.

2. **Desenho do mapa de calor reutilizável (`plotar_atencao`)**
   - Cria a figura `(4.6, 4.0)` quando `ax` não é fornecido, converte `pesos` com `.detach().cpu().numpy()`, desenha a grade com `ax.imshow(..., cmap="YlOrBr", vmin=0, vmax=w.max())`, rotaciona os rótulos do eixo X em `45°` e escreve o valor numérico (`{w[i, j]:.2f}`) no centro de cada célula positiva com contraste automático.

3. **Resumo textual no terminal (`exibir_resumo_mapa`)**
   - Exibe o formato da matriz plotada, os valores mínimo e máximo de peso e qual token recebeu a maior parcela de atenção em cada linha.

4. **Salvamento da imagem em disco (`salvar_mapa_atencao`)**
   - Ajusta as margens com `figura.tight_layout()` e grava o gráfico em [`mapa_calor_atencao.png`](./mapa_calor_atencao.png) (`150` DPI), permitindo inspecionar o resultado mesmo ao rodar o script fora de um notebook.

5. **Detecção do modo de exibição (`backend_interativo`)**
   - Verifica se o backend ativo do `matplotlib` suporta janelas gráficas interativas; se sim, abre a janela com `plt.show()`, e em ambientes *headless* (`Agg`, etc.) fecha a figura de forma limpa sem avisos.

6. **Orquestração (`executar`)**
   - Encadeia o cálculo dos pesos, a chamada `plotar_atencao(pesos, PALAVRAS, TITULO_MAPA)`, o resumo no terminal, o salvamento em PNG e a exibição interativa, retornando `(entradas, pontuacoes, pesos, ax, caminho_grafico)`.

---

## Pré-requisitos

- **Python 3.8+** com as bibliotecas **`torch`** (PyTorch) e **`matplotlib`** instaladas (já configuradas no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo24`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo24.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo24.py
```

Ao executar no terminal do Windows, o script abre a janela interativa do `matplotlib` com o mapa de calor e também salva a imagem em [`mapa_calor_atencao.png`](./mapa_calor_atencao.png).

### Saída esperada

```text
Matriz de atenção plotada: formato (6, 6)
Faixa de pesos: mínimo = 0.0988 | máximo = 0.2379

Maior foco de atenção por token:
  the     -> the     (0.21)
  mad     -> mad     (0.24)
  hatter  -> mad     (0.24)
  poured  -> mad     (0.21)
  more    -> hatter  (0.20)
  tea     -> mad     (0.22)

Mapa de calor salvo em: C:\Repo2026\MeuPriLLM\Passo24\mapa_calor_atencao.png
```

![Mapa de calor da atenção sem pesos aprendidos](./mapa_calor_atencao.png)

> **O que observar na saída:**
> - **O bloco quente `mad` ↔ `hatter` salta aos olhos:** no centro-superior esquerdo do mapa, o quadrado `2 × 2` formado pelas linhas e colunas de `"mad"` e `"hatter"` (`0.24` e `0.23`) aparece no marrom mais escuro — confirmando visualmente, em menos de um segundo, que seus vetores de entrada apontam quase na mesma direção.
> - **Atenção ainda bastante "espalhada":** como não há pesos aprendidos nem escala por temperatura, todas as `36` células ficam entre `0.10` e `0.24`. Quase todo token acaba puxado para as colunas de `"mad"` e `"hatter"` (os vetores com maior norma/alinhamento), inclusive `"poured"` (`0.21`) e `"tea"` (`0.22`).
> - **Células futuras ainda estão visíveis:** repare que o triângulo superior direito inteiro está preenchido (`"the"` já enxerga `"tea"` com peso `0.15`, e `"mad"` já enxerga `"poured"` e `"tea"`). Em um gerador autoregressivo tipo GPT, precisaremos zerar esse triângulo superior com uma máscara causal para impedir que o modelo "espie" o futuro.
>
> **Por que isso importa:** tabelas numéricas funcionam para `6` tokens, mas padrões de atenção só se tornam realmente legíveis quando visualizados como mapas de calor. A partir daqui, reutilizaremos esta mesma função `plotar_atencao()` ao longo de todo o projeto para inspecionar a autoatenção com pesos treináveis (**Query**, **Key**, **Value**), a **máscara causal** (que zerará a metade superior direita do quadrado) e as múltiplas **cabeças de atenção** de um Transformer completo.

---

## Estrutura de funções

| Função | Responsabilidade |
| --- | --- |
| `criar_embeddings_exemplo(valores)` | Converte a lista de coordenadas manuais em um tensor `torch.float32` com formato `(6, 3)`. |
| `calcular_pontuacoes_atencao(entradas)` | Calcula a matriz `(6, 6)` de pontuações de atenção entre todos os pares de tokens com `entradas @ entradas.T`. |
| `calcular_pesos_atencao(pontuacoes, dim)` | Aplica `torch.softmax(pontuacoes, dim=dim)` (padrão `dim=-1`) para normalizar cada linha em pesos positivos que somam `1`. |
| `plotar_atencao(pesos, palavras, titulo, ax, mapa_cores)` | Converte o tensor para NumPy (`detach().cpu().numpy()`), desenha o mapa de calor com `imshow`, configura eixos/título e anota cada célula positiva com contraste automático. |
| `salvar_mapa_atencao(figura, caminho, dpi)` | Aplica `tight_layout()` e grava a figura em PNG no caminho especificado. |
| `backend_interativo()` | Verifica se o backend ativo do `matplotlib` suporta exibição de janela gráfica interativa. |
| `exibir_resumo_mapa(pesos, palavras)` | Imprime o formato da matriz, a faixa de pesos (`mínimo` e `máximo`) e o token de maior atenção para cada linha. |
| `executar(exibir, salvar)` | Orquestra o cálculo dos pesos de atenção, a renderização do mapa de calor, o resumo textual, o salvamento em PNG e a exibição interativa, retornando `(entradas, pontuacoes, pesos, ax, caminho_grafico)`. |
