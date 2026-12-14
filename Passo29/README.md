# Passo 29 — Dropout nos Pesos de Atenção Causal

Nos **Passos 27 e 28**, construímos a máscara causal triangular superior com `-inf` antes do *softmax* e comparamos visualmente a atenção bidirecional com a atenção causal. Antes de empacotar tudo em um módulo reutilizável `CausalAttention`, falta adicionar um ingrediente fundamental de regularização usado em arquiteturas Transformer (como o GPT): o ***dropout*** aplicado diretamente sobre os **pesos de atenção causal**. Neste passo, usamos `torch.nn.Dropout(0.5)` sobre a matriz `pesos_causais` (`6 × 6`) para enxergar exatamente o que a camada faz na prática: zera posições aleatórias e multiplica todos os pesos sobreviventes por `1 / (1 - p)` para preservar o valor esperado da soma.

A ideia central combina três conceitos:

- **Regularização contra dependência excessiva de conexões:** ao zerar aleatoriamente parte dos pesos de atenção durante o treinamento, o *dropout* impede que o modelo dependa sempre dos mesmos pares de tokens (reduzindo *overfitting*) e força a rede a distribuir informação por múltiplos caminhos de contexto.
- **Reescalonamento automático (*inverted dropout*) por `1 / (1 - p)`:** para que a magnitude média da saída da atenção não encolha durante o treinamento, o `nn.Dropout(p)` do PyTorch multiplica automaticamente cada elemento sobrevivente por $\frac{1}{1 - p}$. Com `p = 0.5`, o fator é $\frac{1}{1 - 0{,}5} = 2\times$, mantendo o valor esperado inalterado: $\mathbb{E}[\text{dropout}(w)] = (1 - p)\cdot\frac{w}{1 - p} + p\cdot 0 = w$.
- **Por que `p = 0.5` aqui vs. `p = 0.1` em modelos reais (e desligamento em `eval()`):** usamos `p = 0.5` apenas para tornar os zeros e a dobra (`2x`) imediatamente óbvios na matriz `6 × 6`; em LLMs reais como o GPT-2, a taxa típica de *dropout* na atenção é bem menor (`0.1`). Além disso, ao colocar o modelo em modo de inferência (`model.eval()`), o `nn.Dropout` é desativado automaticamente — graças ao *inverted dropout*, nenhum ajuste extra de escala é necessário na geração de texto.

---

## O que o script faz

O arquivo [`passo29.py`](./passo29.py) reaproveita os *embeddings* manuais do **Passo 19**, o módulo `SelfAttention` do **Passo 26** e a máscara causal do **Passo 27** para demonstrar o efeito do *dropout* sobre os pesos causais em seis etapas principais:

1. **Reaproveitamento de `SelfAttention` e dos *embeddings* (`criar_embeddings_exemplo`, `criar_modulo_atencao`)**
   - Monta o tensor `entradas` (`torch.float32`, formato `(6, 3)`) para `["the", "mad", "hatter", "poured", "more", "tea"]` e instancia `SelfAttention(d_in=3, d_out=2, qkv_bias=False)` com `torch.manual_seed(789)`.

2. **Cálculo das pontuações e dos pesos causais (`calcular_pontuacoes_atencao`, `criar_mascara_causal`, `aplicar_mascara_causal`, `calcular_pesos_causais`)**
   - Projeta `consultas` (`Q`) e `chaves` (`K`), calcula `pontuacoes = consultas @ chaves.T` (`(6, 6)`), aplica a máscara triangular superior com `-torch.inf` (`diagonal=1`) e normaliza cada linha com *softmax* escalado por `√d_k`, reproduzindo exatamente a matriz `pesos_causais` do **Passo 27**.

3. **Criação da camada de *dropout* (`criar_camada_dropout`)**
   - Instancia `torch.nn.Dropout(0.5)` (`TAXA_DROPOUT = 0.5`), configurada em modo de treino por padrão.

4. **Aplicação reproduzível do *dropout* (`aplicar_dropout`)**
   - Fixa `torch.manual_seed(123)` (`SEMENTE_DROPOUT = 123`) e executa `camada_dropout(pesos_causais)`, zerando aleatoriamente parte das conexões e multiplicando os sobreviventes por `1 / (1 - 0.5) = 2x`.

5. **Exibição comparativa antes e depois (`exibir_resultados`)**
   - Imprime no terminal a matriz `pesos_causais` original e a matriz `pesos_com_dropout`, destacando o fator de escala `1/(1-p) = 2x`.

6. **Orquestração e retorno (`executar`)**
   - Conecta todas as etapas e retorna `(entradas, sa, pesos_causais, camada_dropout, pesos_com_dropout)` para eventual reutilização ou inspeção interativa.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`torch`** (PyTorch) instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo29`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo29.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo29.py
```

### Saída esperada

```text
antes do dropout:
 tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.5517, 0.4483, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.3800, 0.3097, 0.3103, 0.0000, 0.0000, 0.0000],
        [0.2758, 0.2460, 0.2462, 0.2319, 0.0000, 0.0000],
        [0.2175, 0.1983, 0.1984, 0.1888, 0.1971, 0.0000],
        [0.1935, 0.1663, 0.1666, 0.1542, 0.1666, 0.1529]],
       grad_fn=<SoftmaxBackward0>)

após o dropout (zeros aparecem, sobreviventes são escalados por 1/(1-p) = 2x):
 tensor([[2.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.7599, 0.6194, 0.6206, 0.0000, 0.0000, 0.0000],
        [0.0000, 0.4921, 0.4925, 0.0000, 0.0000, 0.0000],
        [0.0000, 0.3966, 0.0000, 0.3775, 0.0000, 0.0000],
        [0.0000, 0.3327, 0.3331, 0.3084, 0.3331, 0.0000]],
       grad_fn=<MulBackward0>)
```

> **O que observar na saída:**
> - **Sobreviventes exatamente dobrados (`2x`):** na linha `0` (`"the"`), o peso `1.0000` sobrevive e vira `2.0000`; na linha `2` (`"hatter"`), todos os três pesos sobrevivem e dobram (`0.3800 → 0.7599`, `0.3097 → 0.6194`, `0.3103 → 0.6206`); na linha `5` (`"tea"`), quatro dos seis pesos sobrevivem dobrados (`0.1663 → 0.3327`, `0.1666 → 0.3331`, `0.1542 → 0.3084`, `0.1666 → 0.3331`). As diferenças de `0.0001` vêm apenas do arredondamento na impressão com `4` casas decimais.
> - **Zeros aleatórios — e por que `p = 0.5` é agressivo para sequências curtas:** das `21` conexões válidas do triângulo inferior, `9` foram zeradas e `12` sobreviveram. Na linha `1` (`"mad"`), por acaso ambos os pesos ativos foram zerados (com `p = 0.5`, há `25%` de chance de isso ocorrer em uma linha com `2` elementos). Com a taxa típica de `0.1` usada em produção, essa probabilidade cai para apenas `1%`.
> - **Causalidade e *autograd* preservados:** todas as `15` posições futuras do triângulo superior continuam exatamente `0.0000` (`0 × 2 = 0`), garantindo que o *dropout* nunca vaze informação do futuro. Além disso, `grad_fn=<MulBackward0>` confirma que o tensor segue conectado ao grafo diferenciável, propagando gradientes apenas pelas conexões sobreviventes.
>
> **Por que isso importa:** com a máscara causal e o *dropout* dominados separadamente, já temos todas as peças de uma cabeça de atenção causal pronta para treinamento real. Nos próximos passos, vamos adicionar suporte a ***batches*** (várias sequências em paralelo) e encapsular projeções `Q/K/V`, máscara causal registrada como *buffer* e *dropout* em uma única classe `CausalAttention`, preparando o terreno para **atenção multicabeças (*Multi-Head Attention*)**.

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `SelfAttention` | Subclasse de `torch.nn.Module` (do Passo 26) que fornece as camadas treináveis `W_query`, `W_key` e `W_value`. |
| `criar_embeddings_exemplo(valores)` | Converte a lista de coordenadas manuais em um tensor `torch.float32` com formato `(6, 3)`. |
| `criar_modulo_atencao(dimensao_entrada, dimensao_saida, qkv_bias, semente)` | Fixa `torch.manual_seed(semente)` e instancia `SelfAttention` com inicialização reproduzível. |
| `calcular_pontuacoes_atencao(sa, entradas)` | Projeta `consultas` (`Q`) e `chaves` (`K`) com `sa.W_query` e `sa.W_key` e calcula a matriz `(6, 6)` de pontuações `Q @ K^T`. |
| `criar_mascara_causal(tamanho_contexto, diagonal)` | Constrói a matriz triangular superior `(6, 6)` com `torch.triu(torch.ones(...), diagonal=diagonal)` (`1` = futuro bloqueado). |
| `aplicar_mascara_causal(pontuacoes, mascara)` | Substitui por `-torch.inf` todas as pontuações em que `mascara.bool()` é `True`. |
| `calcular_pesos_causais(pontuacoes_mascaradas, chaves, dim)` | Divide as pontuações mascaradas por `raiz(d_k)` e aplica `torch.softmax(..., dim=dim)` para zerar o futuro e normalizar cada linha. |
| `criar_camada_dropout(taxa)` | Instancia `torch.nn.Dropout(taxa)` para zerar pesos aleatoriamente e reescalar os sobreviventes por `1 / (1 - taxa)`. |
| `aplicar_dropout(camada_dropout, pesos_causais, semente)` | Fixa `torch.manual_seed(semente)` e aplica `camada_dropout(pesos_causais)` com saída reproduzível. |
| `exibir_resultados(pesos_causais, pesos_com_dropout, taxa)` | Imprime os pesos causais antes e depois do *dropout*, indicando o fator de reescalonamento `1/(1-p)`. |
| `executar()` | Orquestra todo o fluxo do Passo 29, exibe os resultados e retorna `(entradas, sa, pesos_causais, camada_dropout, pesos_com_dropout)`. |
