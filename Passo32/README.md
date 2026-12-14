# Passo 32 — Intuição da Normalização de Camada (`LayerNorm` Manual)

No **Passo 31**, definimos o dicionário `GPT_CONFIG_124M`, que especifica o empilhamento de `12` blocos Transformer (`n_layers = 12`) sobre vetores de `768` dimensões (`emb_dim = 768`). Antes de encapsular a **normalização de camada (*Layer Normalization*)** em um módulo PyTorch reutilizável, neste passo construímos a **intuição matemática e visual fazendo a normalização manualmente**: passamos um pequeno lote aleatório por uma camada `Linear + ReLU`, observamos como as ativações saem deslocadas e fora de escala, normalizamos cada linha à mão para atingir **média `~0` e variância `~1`** e plotamos o **antes e depois** lado a lado.

A ideia central combina três conceitos:

- **Normalização por linha (`dim=-1`), independente entre exemplos:** ao contrário da *Batch Normalization* (que depende de estatísticas calculadas entre diferentes exemplos do lote), a *Layer Normalization* calcula média e variância **ao longo das características de cada exemplo individualmente** (`dim=-1`). Usar `keepdim=True` mantém o formato `(2, 1)`, permitindo que o PyTorch faça *broadcasting* automático ao subtrair e dividir a matriz `(2, 6)`.
- **Centralização e padronização via `(out - mean) / sqrt(var)`:** a camada `nn.ReLU()` zera todos os valores negativos, deixando a saída bruta inteiramente acima de `0` (com médias `0.1324` e `0.2170` e variâncias muito pequenas, `0.0231` e `0.0398`). Subtrair a média por linha centraliza os valores em torno do eixo `0`, e dividir pela raiz quadrada da variância (desvio-padrão) ajusta a dispersão para `1` — preservando integralmente o formato relativo da curva de cada exemplo.
- **Estabilidade numérica para arquiteturas profundas:** quando empilhamos dezenas de camadas (como os `12` blocos do GPT-2 no **Passo 31**), pequenas derivas na média e na variância se acumulam exponencialmente, provocando explosão ou desaparecimento de ativações e gradientes. Reenquadrar cada vetor de *features* em média `0` e variância `1` mantém o fluxo numérico estável e acelera a convergência do treinamento.

---

## O que o script faz

O arquivo [`passo32.py`](./passo32.py) demonstra a mecânica interna da normalização de camada antes de transformá-la em uma classe `nn.Module`, organizado em sete etapas principais:

1. **Geração do lote aleatório e da camada `Linear + ReLU` (`criar_lote_exemplo`, `criar_camada_exemplo`)**
   - Fixa `torch.manual_seed(123)` uma única vez no início de `executar()`, gera `lote_exemplo` com `torch.randn(2, 5)` (`2` exemplos, `5` características cada) e cria `nn.Sequential(nn.Linear(5, 6), nn.ReLU())`, produzindo `saida_bruta` de formato `(2, 6)`.

2. **Cálculo de estatísticas por linha (`calcular_estatisticas_por_linha`)**
   - Calcula `tensor.mean(dim=-1, keepdim=...)` e `tensor.var(dim=-1, keepdim=...)` ao longo do último eixo, obtendo uma média e uma variância independentes para cada exemplo do lote.

3. **Normalização manual (`normalizar_manualmente`)**
   - Obtém média e variância com `manter_dimensao=True` (formato `(2, 1)`) e aplica a fórmula `(saida - media) / torch.sqrt(variancia)`, devolvendo o tensor normalizado `(2, 6)`.

4. **Exibição numérica antes e depois (`exibir_resultados`)**
   - Imprime a saída bruta da camada e suas médias/variâncias por linha, ativa `torch.set_printoptions(sci_mode=False)` para facilitar a leitura de números muito próximos de zero e exibe o tensor normalizado acompanhado das novas médias (`~0`) e variâncias (`~1`).

5. **Visualização comparativa lado a lado (`plotar_antes_e_depois`)**
   - Cria uma figura `(8.0, 2.8)` com `plt.subplots(1, 2, figsize=(8.0, 2.8))`, plota as `6` características de cada exemplo (`exemplo 0` e `exemplo 1`) com marcadores `"o-"` e uma linha de referência horizontal em `y = 0` nos painéis `Antes da LayerNorm` e `Depois da LayerNorm`.

6. **Salvamento e exibição interativa (`salvar_grafico`, `backend_interativo`)**
   - Salva o comparativo em [`layernorm_antes_e_depois.png`](./layernorm_antes_e_depois.png) (`150` DPI) e abre a janela interativa do `matplotlib` quando o backend ativo suporta exibição gráfica (ou fecha a figura de forma limpa em ambientes *headless*).

7. **Orquestração (`executar`)**
   - Conecta todas as etapas preservando a sequência exata do gerador aleatório do notebook e retorna `(lote_exemplo, camada, saida_bruta, saida_normalizada, figura, eixos, caminho_grafico)` para eventual inspeção ou reutilização.

---

## Pré-requisitos

- **Python 3.8+** com as bibliotecas **`torch`** (PyTorch) e **`matplotlib`** instaladas (já configuradas no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo32`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo32.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo32.py
```

Ao executar no terminal do Windows, o script abre a janela interativa do `matplotlib` com os dois gráficos lado a lado e também salva a imagem em [`layernorm_antes_e_depois.png`](./layernorm_antes_e_depois.png).

### Saída esperada

```text
saída bruta da camada:
 tensor([[0.2260, 0.3470, 0.0000, 0.2216, 0.0000, 0.0000],
        [0.2133, 0.2394, 0.0000, 0.5198, 0.3297, 0.0000]],
       grad_fn=<ReluBackward0>)

média por linha:     [0.13241837918758392, 0.2170480489730835]
variância por linha: [0.023066405206918716, 0.0398232638835907]

após normalizar:
 tensor([[ 0.6159,  1.4126, -0.8719,  0.5872, -0.8719, -0.8719],
        [-0.0189,  0.1121, -1.0876,  1.5173,  0.5647, -1.0876]],
       grad_fn=<DivBackward0>)

média agora ~0:     [9.934107758624577e-09, 0.0]
variância agora ~1: [0.9999999403953552, 0.9999998807907104]

Gráfico comparativo salvo em: C:\Repo2026\MeuPriLLM\Passo32\layernorm_antes_e_depois.png
```

![Comparação das ativações antes e depois da LayerNorm](./layernorm_antes_e_depois.png)

> **O que observar na saída:**
> - **Média `~0` e variância `~1` por linha (com precisão de ponto flutuante):** no `exemplo 0`, a média sai de `0.1324` para `9.93e-09` (praticamente zero em `float32`) e a variância salta de `0.0231` para `1.0000`. No `exemplo 1`, a média vai de `0.2170` para `0.0` exato e a variância vai de `0.0398` para `1.0000` — cada linha normalizada por conta própria, sem misturar dados de um exemplo no outro.
> - **Mesmo perfil visual, nova escala centrada em zero:** compare os dois painéis da imagem. As duas curvas mantêm exatamente os mesmos picos e vales (o `exemplo 0` continua atingindo seu máximo na feature `1`, e o `exemplo 1` na feature `3`), mas antes todas as ativações ficavam achatadas acima de `0` (entre `0.00` e `0.52` por causa da `ReLU`), enquanto depois distribuem-se simetricamente em torno da linha cinza `y = 0` (entre `-1.09` e `+1.52`).
> - **Os zeros da `ReLU` viram valores negativos iguais em cada linha:** como as features `2`, `4` e `5` do `exemplo 0` eram todas `0.0000`, após subtrair a média e dividir pelo desvio-padrão elas assumem juntas o mesmo valor `-0.8719` (e `-1.0876` nas features `2` e `5` do `exemplo 1`).
>
> **Por que isso importa:** fazer a conta manualmente deixa transparente que a *Layer Normalization* não tem mistério — é apenas centralizar e escalar cada vetor de ativações. Porém, em um LLM real ainda faltam dois cuidados essenciais que implementaremos no próximo passo dentro de uma classe reutilizável **`LayerNorm(nn.Module)`**: somar uma pequena constante `eps` dentro da raiz quadrada para evitar divisão por zero, e adicionar dois vetores treináveis (`scale` e `shift`) para que o próprio modelo possa reajustar a escala e o deslocamento ideais durante o treinamento.

---

## Estrutura de funções

| Função | Responsabilidade |
| --- | --- |
| `criar_lote_exemplo(num_exemplos, dimensao_entrada, semente)` | Gera o tensor aleatório normal `(2, 5)` representando um lote de exemplos de entrada. |
| `criar_camada_exemplo(dimensao_entrada, dimensao_saida, semente)` | Monta a camada sequencial `nn.Sequential(nn.Linear(5, 6), nn.ReLU())`. |
| `calcular_estatisticas_por_linha(tensor, dim, manter_dimensao)` | Calcula média e variância ao longo do último eixo (`dim=-1`), com opção de `keepdim=True`. |
| `normalizar_manualmente(saida)` | Subtrai a média por linha e divide por `torch.sqrt(variancia)`, devolvendo `(normalizada, media, variancia)`. |
| `exibir_resultados(saida_bruta, saida_normalizada)` | Imprime os tensores, médias e variâncias por linha antes e depois da normalização (usando `sci_mode=False`). |
| `plotar_antes_e_depois(...)` | Desenha lado a lado (`1 × 2`) os valores das características de cada exemplo antes e depois da LayerNorm. |
| `salvar_grafico(figura, caminho, dpi)` | Aplica `tight_layout()` e grava a figura comparativa em PNG no caminho especificado. |
| `backend_interativo()` | Verifica se o backend ativo do `matplotlib` suporta abertura de janela gráfica interativa. |
| `executar(exibir, salvar, semente)` | Orquestra todo o fluxo do Passo 32, salva o PNG, exibe as métricas e retorna `(lote_exemplo, camada, saida_bruta, saida_normalizada, figura, eixos, caminho_grafico)`. |
