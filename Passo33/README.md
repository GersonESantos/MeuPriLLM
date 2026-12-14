# Passo 33 — Normalização de Camada Reutilizável (`LayerNorm`)

No **Passo 32**, construímos a intuição matemática e visual da normalização de camada fazendo a conta manualmente sobre a saída de uma camada `Linear + ReLU`. Neste passo, encapsulamos exatamente essa normalização dentro de uma **classe PyTorch reutilizável — `LayerNorm(nn.Module)`** — pronta para ser encaixada dentro dos blocos Transformer do nosso modelo GPT (configurado no **Passo 31**), acrescentando proteção contra divisão por zero (`eps`), variância populacional compatível com o GPT-2 (`unbiased=False`) e dois vetores de parâmetros treináveis (`scale` e `shift`).

A ideia central combina três conceitos:

- **Estabilidade numérica (`eps = 1e-5`) e variância populacional (`unbiased=False`):** somamos uma constante minúscula `self.eps = 1e-5` dentro da raiz quadrada (`torch.sqrt(variancia + self.eps)`) para impedir qualquer divisão por zero caso todas as *features* de um vetor sejam idênticas (variância `0`). Além disso, usamos `unbiased=False` (dividindo por $n$ em vez de $n - 1$, sem a correção de Bessel), exatamente como faz a implementação oficial do GPT-2 e o `torch.nn.LayerNorm` do PyTorch.
- **Dois ajustes treináveis (`scale` e `shift` como `nn.Parameter`):** forçar todas as ativações a terem sempre média `0` e variância `1` poderia restringir o poder expressivo da rede caso uma camada precise de outra escala ou deslocamento. Por isso, aplicamos uma transformação afim aprendível elemento a elemento: `self.scale * x_normalizado + self.shift`. Como `scale` inicia em `torch.ones(emb_dim)` (`1`) e `shift` em `torch.zeros(emb_dim)` (`0`), a camada começa sem distorcer a normalização e aprende o ajuste ideal durante o treinamento via *backpropagation*.
- **Independência do formato inicial (`(..., emb_dim)`):** como média e variância são calculadas ao longo do último eixo (`dim=-1, keepdim=True`), a mesma classe `LayerNorm` funciona sem nenhuma alteração tanto sobre tensores 2D `(batch, emb_dim)` — como o `(2, 6)` deste teste — quanto sobre sequências 3D `(batch, num_tokens, emb_dim)` — como `(batch, 1024, 768)` dentro dos `12` blocos Transformer do GPT-2.

---

## O que o script faz

O arquivo [`passo33.py`](./passo33.py) reproduz a mesma saída bruta `(2, 6)` do **Passo 32** e a passa pelo módulo `LayerNorm`, organizado em cinco etapas principais:

1. **Definição da classe `LayerNorm(nn.Module)`**
   - Em `__init__(self, emb_dim, eps=1e-5)`, chama `super().__init__()`, guarda `self.eps` e registra dois vetores treináveis de tamanho `emb_dim`: `self.scale = nn.Parameter(torch.ones(emb_dim))` e `self.shift = nn.Parameter(torch.zeros(emb_dim))`.
   - Em `forward(self, x)`, calcula `media = x.mean(dim=-1, keepdim=True)` e `variancia = x.var(dim=-1, keepdim=True, unbiased=False)`, padroniza com `(x - media) / torch.sqrt(variancia + self.eps)` e retorna `self.scale * x_normalizado + self.shift` preservando o formato exato de `x`.

2. **Reprodução da saída bruta do Passo 32 (`criar_lote_exemplo`, `criar_camada_exemplo`)**
   - Fixa `torch.manual_seed(123)` uma única vez no início de `executar()`, gera `lote_exemplo` com `torch.randn(2, 5)` e aplica `nn.Sequential(nn.Linear(5, 6), nn.ReLU())`, obtendo exatamente o mesmo tensor `saida_bruta` de formato `(2, 6)`.

3. **Instanciação e passagem direta (`criar_layer_norm`, `executar`)**
   - Cria `ln = LayerNorm(emb_dim=6)` e calcula `saida_normalizada = ln(saida_bruta)`, mantendo o tensor conectado ao grafo de diferenciação automática (*autograd*).

4. **Verificação das estatísticas por linha (`calcular_estatisticas_por_linha`, `exibir_resultados`)**
   - Calcula `mean(dim=-1)` e `var(dim=-1, unbiased=False)` da saída normalizada, ativa `torch.set_printoptions(sci_mode=False)` para facilitar a leitura do tensor e usa `.detach().tolist()` para exibir as métricas no terminal sem rastreamento desnecessário de gradientes.

5. **Orquestração e retorno (`executar`)**
   - Conecta todas as etapas e retorna `(lote_exemplo, camada, saida_bruta, ln, saida_normalizada)` para eventual reutilização ou inspeção interativa (como conferir `list(ln.parameters())`).

---

## Pré-requisitos

- **Python 3.8+** com a biblioteca **`torch`** (PyTorch) instalada (já configurada no ambiente virtual `.venv` do **Passo 01**).

---

## Como executar

Dentro da pasta `Passo33`, com o ambiente virtual ativado no PowerShell:

```powershell
python passo33.py
```

Ou chamando diretamente o Python do `.venv` criado no `Passo01`:

```powershell
..\Passo01\.venv\Scripts\python.exe passo33.py
```

### Saída esperada

```text
saída normalizada (LayerNorm):
 tensor([[ 0.6745,  1.5470, -0.9549,  0.6431, -0.9549, -0.9549],
        [-0.0207,  0.1228, -1.1913,  1.6619,  0.6186, -1.1913]],
       grad_fn=<AddBackward0>)

média: [0.0, -1.9868215517249155e-08]
var:   [0.9994800090789795, 0.9996987581253052]   (ligeiramente abaixo de 1 por causa do eps)
```

> **O que observar na saída:**
> - **Variâncias ligeiramente abaixo de `1` (`0.99948` e `0.99970`):** ao adicionar `eps = 1e-5` no denominador $\sqrt{\text{var} + \varepsilon}$, o divisor fica marginalmente maior que o desvio-padrão real, comprimindo a variância final para $\frac{\text{var}}{\text{var} + \varepsilon}$. Como o `exemplo 0` tinha variância bruta menor que o `exemplo 1`, `eps` tem um peso relativo um pouco maior na primeira linha (`0.99948` vs. `0.99970`).
> - **Diferença em relação ao Passo 32 (`0.6745` vs. `0.6159`) por causa de `unbiased=False`:** no **Passo 32**, `tensor.var()` usava o padrão `unbiased=True` (dividindo por $n - 1 = 5$). Aqui, `unbiased=False` divide por $n = 6$, produzindo uma variância menor por um fator de $5/6$ e escalando os valores normalizados por $\sqrt{6/5} \approx 1{,}0954$ (`0.6159 × 1.0954 ≈ 0.6745`). Para o `emb_dim = 768` do GPT-2, essa razão cai para $\sqrt{768/767} \approx 1{,}00065$, mas manter `unbiased=False` garante compatibilidade exata com os pesos pré-treinados do GPT-2.
> - **Parâmetros treináveis registrados e `grad_fn=<AddBackward0>`:** diferente do `DivBackward0` visto na normalização manual do **Passo 32**, o tensor agora termina em `grad_fn=<AddBackward0>` por causa da soma `+ self.shift` (após `self.scale * x_normalizado`). Nesta demonstração (`emb_dim = 6`), `ln` registra `12` parâmetros aprendíveis (`6` em `scale` + `6` em `shift`); no GPT-2 (`emb_dim = 768`), cada `LayerNorm` adiciona `1.536` parâmetros treináveis. Além disso, `.detach()` desconecta as estatísticas do grafo de gradientes apenas para impressão limpa.
>
> **Por que isso importa:** `LayerNorm` aparece **duas vezes em cada bloco Transformer** (antes da atenção multicabeças e antes da rede *Feed-Forward*, no esquema *Pre-LN* do GPT-2) e mais uma vez ao final da pilha de blocos antes da projeção de vocabulário — totalizando `25` instâncias no GPT-2 pequeno (`12` camadas). Com `MultiHeadAttention` (**Passo 30**), `GPT_CONFIG_124M` (**Passo 31**) e `LayerNorm` (**Passo 33**) prontos, faltam apenas a ativação **GELU**, a rede ***Feed-Forward*** e as **conexões residuais** para montarmos o `TransformerBlock` completo.

---

## Estrutura de classes e funções

| Classe / Função | Responsabilidade |
| --- | --- |
| `LayerNorm` | Subclasse de `torch.nn.Module` que implementa a normalização de camada reutilizável com `eps`, `unbiased=False` e parâmetros treináveis `scale` e `shift`. |
| `LayerNorm.__init__(emb_dim, eps)` | Chama `super().__init__()`, define `self.eps` (`1e-5`) e registra `self.scale` (inicializado em `1`) e `self.shift` (inicializado em `0`) como `nn.Parameter`. |
| `LayerNorm.forward(x)` | Calcula média e variância (`unbiased=False`) em `dim=-1` com `keepdim=True`, normaliza `(x - media) / sqrt(variancia + eps)` e aplica `self.scale * x_normalizado + self.shift`. |
| `criar_lote_exemplo(num_exemplos, dimensao_entrada, semente)` | Gera o tensor aleatório normal `(2, 5)` reproduzindo a entrada do Passo 32. |
| `criar_camada_exemplo(dimensao_entrada, dimensao_saida, semente)` | Monta a camada sequencial `nn.Sequential(nn.Linear(5, 6), nn.ReLU())`. |
| `criar_layer_norm(emb_dim, eps)` | Instancia o módulo `LayerNorm(emb_dim=emb_dim, eps=eps)`. |
| `calcular_estatisticas_por_linha(tensor, dim, unbiased)` | Calcula média e variância ao longo do último eixo (`dim=-1`), com `unbiased=False` por padrão. |
| `exibir_resultados(saida_normalizada)` | Imprime o tensor normalizado (`sci_mode=False`) e as médias/variâncias por linha com `.detach().tolist()`. |
| `executar(semente)` | Orquestra a reprodução da saída bruta, a aplicação de `LayerNorm(emb_dim=6)` e a exibição das métricas, retornando `(lote_exemplo, camada, saida_bruta, ln, saida_normalizada)`. |
