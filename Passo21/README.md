# Passo 21 — Pesos de Atenção com Softmax (Normalização das Pontuações)

No **Passo 20**, calculamos as **pontuações brutas de atenção** (*attention scores*) entre o token de consulta `"mad"` (`x^2`) e cada palavra da frase *"the mad hatter poured more tea"* usando o produto escalar (`torch.dot`). Neste passo, transformamos essas seis pontuações brutas em **pesos de atenção** (*attention weights*) normalizados usando **`torch.softmax(..., dim=0)`**, produzindo uma distribuição de probabilidades cujos valores são estritamente positivos e somam exatamente `1`.

A ideia central combina três conceitos:

- **De pontuações brutas para uma "receita" válida (*softmax*):** pontuações de produto escalar podem assumir qualquer valor real (inclusive negativo ou muito grande) e não somam `1`. O *softmax* aplica a exponencial em cada pontuação e divide pela soma total — `softmax(s_i) = exp(s_i) / sum(exp(s_j))` — garantindo pesos no intervalo `(0, 1)` que somam `1.0000`, prontos para ponderar uma combinação dos vetores da frase.
- **O papel de `dim=0` e o efeito da exponencial:** como `pontuacoes` é um tensor 1-D de formato `(6,)`, `dim=0` indica *"normalize ao longo do único eixo disponível"*. Além de normalizar, a função exponencial acentua diferenças entre pontuações altas e baixas, dando destaque aos tokens mais alinhados com a consulta sem zerar completamente a contribuição dos demais.
- **Leitura intuitiva com barras proporcionais:** multiplicar cada peso por `100` e renderizar blocos `"█"` gera um pequeno gráfico de barras no terminal, permitindo comparar visualmente a fração de atenção que `"mad"` atribui a cada token da sequência.

---

## O que o script faz

O arquivo [`passo21.py`](./passo21.py) reaproveita os *embeddings* manuais do **Passo 19** e as pontuações de atenção do **Passo 20**, aplicando o *softmax* para obter e visualizar os pesos de atenção de `"mad"`, em cinco etapas principais:

1. **Construção dos *embeddings* de exemplo (`criar_embeddings_exemplo`)**
   - Monta o tensor `entradas` (`torch.float32`, formato `(6, 3)`) com os seis vetores 3D correspondentes a `["the", "mad", "hatter", "poured", "more", "tea"]`.

2. **Cálculo das pontuações brutas (`calcular_pontuacoes_atencao`)**
   - Seleciona o vetor de consulta `consulta = entradas[1]` (`"mad"`, formato `(3,)`) e calcula o produto escalar `torch.dot(consulta, x_i)` contra cada um dos `6` tokens, gerando o tensor 1-D `pontuacoes` (formato `(6,)`).

3. **Normalização via *softmax* (`calcular_pesos_atencao`)**
   - Aplica `torch.softmax(pontuacoes, dim=0)`, convertendo as seis pontuações brutas em seis pesos positivos cuja soma é `1`.

4. **Exibição dos pesos e gráfico de barras (`exibir_pesos_atencao`)**
   - Imprime cada token com seu peso formatado em `4` casas decimais seguido de uma barra proporcional (`"█" * int(peso * 100)`).
   - Imprime a soma total (`pesos.sum()`) para confirmar que a distribuição fecha em `1.0000`.

5. **Orquestração (`executar`)**
   - Encadeia criação dos *embeddings*, cálculo das pontuações, normalização com *softmax* e exibição dos resultados, retornando `(entradas, consulta, pontuacoes, pesos)` para eventual reutilização ou inspeção interativa.

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`torch`** (PyTorch) instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo21`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo21.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo21.py
```

### Saída esperada

```text
  the     0.1385  █████████████
  mad     0.2379  ███████████████████████
  hatter  0.2333  ███████████████████████
  poured  0.1240  ████████████
  more    0.1082  ██████████
  tea     0.1581  ███████████████

soma = 1.0000   <- agora é uma receita válida (deve imprimir 1.0000)
```

> **O que observar na saída:**
> - **A ordem de relevância é preservada:** `"mad"` (`0.2379`, ~23,8%) e `"hatter"` (`0.2333`, ~23,3%) lideram com folga — juntos concentram quase **47%** de toda a atenção, seguidos por `"tea"` (`0.1581`), `"the"` (`0.1385`), `"poured"` (`0.1240`) e `"more"` (`0.1082`).
> - **Todos os pesos são positivos e somam `1.0000`:** nenhum token recebe peso zero ou negativo, e `pesos.sum()` confirma `1.0000`, formando uma distribuição de probabilidades pronta para fazer a média ponderada dos vetores.
> - **Por que usar `torch.softmax` em vez de dividir pela soma simples:** além de funcionar mesmo quando existem pontuações negativas (algo comum em *embeddings* reais), a implementação do PyTorch já trata estabilidade numérica (subtraindo o valor máximo antes da exponencial para evitar *overflow*) e possui gradiente bem comportado para o treinamento.
>
> **Por que isso importa:** com os **pesos de atenção** `attn_weights_2` em mãos, temos exatamente "quanto" de cada palavra da frase deve entrar na mistura. O próximo passo será multiplicar cada peso pelo respectivo vetor de entrada `x^i` e somar tudo para construir o **vetor de contexto** (`z^2`) de `"mad"`.

---

## Estrutura de funções

| Função | Responsabilidade |
| --- | --- |
| `criar_embeddings_exemplo(valores)` | Converte a lista de coordenadas manuais em um tensor `torch.float32` com formato `(6, 3)`. |
| `calcular_pontuacoes_atencao(entradas, indice_consulta)` | Seleciona o vetor de consulta (`indice_consulta`) e calcula o produto escalar (`torch.dot`) contra cada token de `entradas`. |
| `calcular_pesos_atencao(pontuacoes, dim)` | Aplica `torch.softmax(pontuacoes, dim=dim)` para normalizar as pontuações brutas em pesos de atenção positivos que somam `1`. |
| `exibir_pesos_atencao(pesos, palavras, escala_barra)` | Imprime cada token com seu peso (`4` casas decimais), uma barra proporcional em texto e a soma final (`1.0000`). |
| `executar()` | Orquestra a criação dos *embeddings*, o cálculo das pontuações, a normalização via *softmax*, a exibição formatada e retorna `(entradas, consulta, pontuacoes, pesos)`. |
