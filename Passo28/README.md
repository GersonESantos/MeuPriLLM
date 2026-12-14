# Passo 28 — Comparação Visual: Atenção Bidirecional vs. Causal

No **Passo 27**, construímos a máscara causal triangular superior com `torch.triu(..., diagonal=1)` e aplicamos `-inf` antes do *softmax* para impedir que tokens olhassem para o futuro, imprimindo as matrizes numéricas no terminal. Neste passo, colocamos a **atenção bidirecional (sem máscara, "trapaceando")** e a **atenção causal (com máscara, "sem espiar")** **lado a lado** usando a função visual **`plotar_atencao()`** introduzida no **Passo 24** — deixando evidente, em um único olhar, o formato triangular que fundamenta a geração autoregressiva de texto nos LLMs.

A ideia central combina três conceitos:

- **Comparação controlada sobre as mesmas pontuações `Q @ K^T`:** tanto a matriz bidirecional quanto a matriz causal nascem exatamente do mesmo módulo `SelfAttention(d_in=3, d_out=2)` (semente `789`) e das mesmas pontuações brutas `consultas @ chaves.T`. A única diferença entre o painel esquerdo e o painel direito é a aplicação de `-inf` no triângulo superior antes do *softmax* escalado — isolando o efeito puro da máscara causal.
- **Reaproveitamento da função `plotar_atencao(..., ax=...)` em grade `1 × 2`:** no **Passo 24**, projetamos `plotar_atencao()` com dois detalhes pensados exatamente para este momento: aceitar um eixo externo (`ax=eixos[0]` e `ax=eixos[1]` criados por `plt.subplots(1, 2, figsize=(9, 4))`) e anotar apenas células com `w[i, j] > 0`, deixando o triângulo superior zerado completamente limpo no painel causal.
- **Por que o triângulo impõe geração da esquerda para a direita:** no mapa causal, o **token 1 (`"the"`)** só enxerga a si mesmo (`1.00`), o **token 2 (`"mad"`)** enxerga `2` posições, e assim por diante até o **token 6 (`"tea"`)**, que enxerga toda a frase de forma idêntica à atenção bidirecional. Essa dependência estritamente voltada para trás é exatamente o motivo pelo qual um LLM tipo GPT gera texto **da esquerda para a direita, um token por vez**.

---

## O que o script faz

O arquivo [`passo28.py`](./passo28.py) combina os *embeddings* do **Passo 19**, a visualização `plotar_atencao()` do **Passo 24**, o módulo `SelfAttention` do **Passo 26** e a máscara causal do **Passo 27** em sete etapas principais:

1. **Reaproveitamento de `SelfAttention` e dos *embeddings* (`criar_embeddings_exemplo`, `criar_modulo_atencao`)**
   - Monta o tensor `entradas` (`torch.float32`, formato `(6, 3)`) para `["the", "mad", "hatter", "poured", "more", "tea"]` e instancia `SelfAttention(d_in=3, d_out=2, qkv_bias=False)` com `torch.manual_seed(789)`.

2. **Cálculo das pontuações brutas (`calcular_pontuacoes_atencao`)**
   - Projeta `consultas = sa.W_query(entradas)` e `chaves = sa.W_key(entradas)` (`(6, 2)`) e calcula a matriz compartilhada `pontuacoes = consultas @ chaves.T` (`(6, 6)`).

3. **Cálculo das duas versões de pesos (`calcular_pesos_bidirecionais`, `criar_mascara_causal`, `aplicar_mascara_causal`, `calcular_pesos_causais`)**
   - **Versão bidirecional:** aplica `torch.softmax(pontuacoes / (d_k ** 0.5), dim=-1)` diretamente sobre todas as `36` células (permitindo acesso ao futuro).
   - **Versão causal:** constrói a máscara `torch.triu(torch.ones(6, 6), diagonal=1)`, substitui as `15` posições futuras por `-torch.inf` via `masked_fill()` e aplica o mesmo *softmax* escalado.

4. **Renderização lado a lado (`plotar_atencao`, `criar_comparacao_mapas`)**
   - Cria uma figura `(9.0, 4.0)` com `plt.subplots(1, 2, figsize=(9.0, 4.0))`, desenha `✗ Bidirecional (trapaceando)` em `eixos[0]` e `✓ Causal (sem espiar)` em `eixos[1]`, e ajusta o espaçamento com `figura.tight_layout()`.

5. **Resumo comparativo no terminal (`exibir_resumo_comparacao`)**
   - Conta quantas conexões permanecem ativas em cada versão (`36/36` vs. `21/36`), destaca a mudança no token 1 (`0.19 -> 1.00`) e a igualdade exata na última linha (token 6), e imprime a conclusão sobre geração autoregressiva da esquerda para a direita.

6. **Salvamento e exibição interativa (`salvar_mapa_atencao`, `backend_interativo`)**
   - Grava o comparativo em [`mapa_calor_bidirecional_vs_causal.png`](./mapa_calor_bidirecional_vs_causal.png) (`150` DPI) e abre a janela interativa do `matplotlib` quando o backend ativo suporta exibição gráfica (ou fecha a figura de forma limpa em ambientes *headless*).

7. **Orquestração (`executar`)**
   - Conecta todas as etapas e retorna `(entradas, sa, pesos_bidirecionais, pesos_causais, figura, eixos, caminho_grafico)` para eventual reutilização ou inspeção interativa.

---

## Pré-requisitos

- **Python 3.8+** com as bibliotecas **`torch`** (PyTorch) e **`matplotlib`** instaladas (já configuradas no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo28`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo28.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo28.py
```

Ao executar no terminal do Windows, o script abre a janela interativa do `matplotlib` com os dois mapas lado a lado e também salva a imagem em [`mapa_calor_bidirecional_vs_causal.png`](./mapa_calor_bidirecional_vs_causal.png).

### Saída esperada

```text
Bidirecional (trapaceando): 36/36 conexões ativas (todos os tokens enxergam o futuro)
Causal (sem espiar):        21/36 conexões ativas (15 posições futuras zeradas)

Token 1 ('the'): peso em si mesmo sobe de 0.19 -> 1.00
Token 6 ('tea'): última linha idêntica nos dois mapas (diferença máxima = 0.000000)

O token 1 só consegue ver a si mesmo. O token 6 vê tudo. Esse triângulo é o motivo pelo qual
um LLM gera texto da esquerda para a direita, um token por vez.

Mapa de calor comparativo salvo em: C:\Repo2026\MeuPriLLM\Passo28\mapa_calor_bidirecional_vs_causal.png
```

![Comparação lado a lado entre atenção bidirecional e atenção causal](./mapa_calor_bidirecional_vs_causal.png)

> **O que observar na saída:**
> - **Quadrado cheio (`36/36`) vs. triângulo inferior (`21/36`):** no painel esquerdo, todas as `36` células têm peso positivo (entre `0.15` e `0.20`), pois cada token consulta a frase inteira — `"the"` já observa `"tea"` com peso `0.15`. No painel direito, as `15` células acima da diagonal desaparecem por completo (`0.00`), deixando apenas o triângulo inferior de `21` conexões válidas (`1 + 2 + 3 + 4 + 5 + 6 = 21`).
> - **Contraste de escala de cores entre os dois painéis:** como `plotar_atencao()` escala a paleta `YlOrBr` de `0` até `w.max()` em cada mapa separadamente, o painel esquerdo parece uniformemente alaranjado/marrom (seu máximo é `0.20`), enquanto no painel direito o máximo sobe para `1.00` na célula `("the", "the")` — deixando o canto superior esquerdo em marrom escuro e suavizando gradualmente o tom conforme mais tokens entram no contexto das linhas seguintes.
> - **Primeira linha muda radicalmente; última linha permanece idêntica:** na linha `0` (`"the"`), o peso em si mesmo salta de `0.19` para `1.00` porque os outros cinco tokens foram bloqueados. Já na linha `5` (`"tea"`), como não existe nenhum token depois dela, os seis valores (`0.19, 0.17, 0.17, 0.15, 0.17, 0.15`) são exatamente os mesmos nos dois gráficos (`diferença máxima = 0.000000`).
>
> **Por que isso importa:** esse contraste visual resume a diferença fundamental entre arquiteturas **bidirecionais** (como o BERT, ótimas para entender texto completo já disponível) e arquiteturas **causais/autoregressivas** (como o GPT, desenhadas para prever e gerar o próximo token sem vazar o futuro). Nos próximos passos, vamos adicionar ***dropout*** aos pesos de atenção causal, habilitar suporte a ***batches*** e empacotar tudo em um módulo reutilizável `CausalAttention`.

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `SelfAttention` | Subclasse de `torch.nn.Module` (do Passo 26) que fornece as camadas treináveis `W_query`, `W_key` e `W_value`. |
| `criar_embeddings_exemplo(valores)` | Converte a lista de coordenadas manuais em um tensor `torch.float32` com formato `(6, 3)`. |
| `criar_modulo_atencao(dimensao_entrada, dimensao_saida, qkv_bias, semente)` | Fixa `torch.manual_seed(semente)` e instancia `SelfAttention` com inicialização reproduzível. |
| `calcular_pontuacoes_atencao(sa, entradas)` | Projeta `consultas` (`Q`) e `chaves` (`K`) com `sa.W_query` e `sa.W_key` e calcula a matriz `(6, 6)` de pontuações `Q @ K^T`. |
| `calcular_pesos_bidirecionais(pontuacoes, chaves, dim)` | Divide as pontuações brutas por `raiz(d_k)` e aplica `torch.softmax(..., dim=dim)` sem máscara (versão bidirecional). |
| `criar_mascara_causal(tamanho_contexto, diagonal)` | Constrói a matriz triangular superior `(6, 6)` com `torch.triu(torch.ones(...), diagonal=diagonal)` (`1` = futuro bloqueado). |
| `aplicar_mascara_causal(pontuacoes, mascara)` | Substitui por `-torch.inf` todas as pontuações em que `mascara.bool()` é `True`. |
| `calcular_pesos_causais(pontuacoes_mascaradas, chaves, dim)` | Divide as pontuações mascaradas por `raiz(d_k)` e aplica `torch.softmax(..., dim=dim)` para zerar o futuro e normalizar cada linha. |
| `plotar_atencao(pesos, palavras, titulo, ax, mapa_cores)` | Converte o tensor para NumPy (`detach().cpu().numpy()`), desenha o mapa de calor com `imshow` e anota cada célula positiva com contraste automático. |
| `criar_comparacao_mapas(...)` | Cria a figura `1 × 2` com `plt.subplots(1, 2, figsize=(9.0, 4.0))` e plota lado a lado os mapas bidirecional e causal. |
| `salvar_mapa_atencao(figura, caminho, dpi)` | Aplica `tight_layout()` e grava a figura comparativa em PNG no caminho especificado. |
| `backend_interativo()` | Verifica se o backend ativo do `matplotlib` suporta exibição de janela gráfica interativa. |
| `exibir_resumo_comparacao(pesos_bidirecionais, pesos_causais, palavras)` | Imprime a contagem de conexões ativas, a comparação dos tokens 1 e 6 e a explicação sobre geração da esquerda para a direita. |
| `executar(exibir, salvar)` | Orquestra todo o fluxo do Passo 28, salva o PNG, exibe o resumo e retorna `(entradas, sa, pesos_bidirecionais, pesos_causais, figura, eixos, caminho_grafico)`. |
