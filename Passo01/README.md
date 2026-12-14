# Passo 01 — Preparação do Ambiente e Verificação das Bibliotecas

Este diretório marca o início do projeto **LLM do Zero**. O script `passo01.py` verifica se as bibliotecas essenciais estão instaladas no ambiente Python, imprime a versão de cada uma e confirma se o PyTorch está usando a GPU via CUDA.

---

## O que `passo01.py` faz

O script usa `importlib.metadata.version` para checar três pacotes fundamentais e, em seguida, consulta o PyTorch para confirmar o suporte a GPU (CUDA):

| Biblioteca | Para que serve no projeto |
| --- | --- |
| **`torch`** (PyTorch) | Construção e treinamento da rede neural (LLM), aproveitando a GPU NVIDIA via CUDA. |
| **`tiktoken`** | Tokenizador compatível com o GPT-2 (converte texto em sequências numéricas e vice-versa). |
| **`matplotlib`** | Geração de gráficos (por exemplo, evolução da perda durante o treinamento). |

Quando um pacote é encontrado, sua versão é exibida. Caso contrário, o script mostra `❌ NOT INSTALLED  ->  python -m pip install <pacote>`. Ao final, exibe também a versão do CUDA, o modelo da GPU e a quantidade de VRAM detectada.

---

## Passo a passo para configurar e rodar (Windows / PowerShell)

No diretório `Passo01`:

1. **Criar o ambiente virtual:**

   ```powershell
   python -m venv .venv
   ```

2. **Ativar o ambiente virtual:**

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   Você saberá que deu certo quando aparecer `(.venv)` no início da linha do terminal.

3. **Instalar as bibliotecas** (com PyTorch compilado para GPU NVIDIA / CUDA 12.8):

   ```powershell
   python -m pip install tiktoken matplotlib
   python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```

   > Se você não tiver GPU NVIDIA, instale o PyTorch padrão para CPU com `python -m pip install torch`.

4. **Executar o script:**

   ```powershell
   python passo01.py
   ```

   *(Alternativamente, sem ativar o ambiente: `.\.venv\Scripts\python.exe passo01.py`.)*

---

## Problemas comuns no Windows

### 1. `❌ NOT INSTALLED` mesmo após instalar em outro projeto

Ao executar `python passo01.py` sem ativar o `.venv`, o Windows usa o **Python global do sistema**, que não possui as bibliotecas instaladas. Além disso, ambientes virtuais (`.venv`) de outras pastas são isolados entre si.

Certifique-se de criar e ativar o `.venv` dedicado desta pasta antes de instalar e executar.

### 2. Erro de `ExecutionPolicy` ao ativar o `.venv` no PowerShell

Por padrão, o Windows PowerShell bloqueia a execução de scripts `.ps1`, o que impede `.\.venv\Scripts\Activate.ps1` de rodar. Se a ativação falhar, o comando `python` continua apontando para o Python global.

Para liberar scripts locais apenas para o seu usuário (necessário uma única vez):

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

*(Confirme com `S` quando solicitado.)*

### 3. Bloqueio de `pip.exe` pelo Controle de Aplicativo do Windows

Em alguns ambientes Windows, executar `pip install ...` diretamente dentro do `.venv` pode falhar com:

> `Falha na execução do programa 'pip.exe': Uma política de Controle de Aplicativo bloqueou este arquivo`

Isso acontece porque o executável `pip.exe` gerado dentro de `.venv\Scripts\` não possui assinatura digital. A solução recomendada pelo próprio Python é invocar o `pip` como módulo usando `python -m pip`:

```powershell
python -m pip install tiktoken matplotlib
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

### 4. PyTorch instalado sem suporte à GPU (`CUDA: False`)

No Windows, executar `python -m pip install torch` sem `--index-url` instala a versão **apenas para CPU**. Para usar uma GPU NVIDIA, desinstale o pacote CPU e reinstale a versão CUDA:

```powershell
python -m pip uninstall -y torch
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

---

## Saída esperada

Saída obtida neste ambiente:

```text
torch        2.11.0+cu128
tiktoken     0.14.0
matplotlib   3.11.2
cuda         ✅ 12.8 (NVIDIA GeForce RTX 4090 — 24.0 GB)
```

Para testar rapidamente uma operação de tensor diretamente na GPU:

```powershell
python -c "import torch; x = torch.randn(512, 512, device='cuda'); y = x @ x; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0), y.device)"
```

Saída obtida neste ambiente:

```text
CUDA: True NVIDIA GeForce RTX 4090 cuda:0
```
# Passo 01 — Explicação Detalhada do que Fizemos

Este documento registra, em detalhes, tudo o que foi feito no diretório `Passo01` para preparar o ambiente Python do projeto **LLM do Zero**, resolver os problemas encontrados no Windows, ativar a GPU **NVIDIA GeForce RTX 4090** no PyTorch, validar as bibliotecas instaladas e organizar a documentação.

---

## 1. Objetivo do Passo 01

Antes de começar a programar um modelo de linguagem (LLM), precisamos garantir que o ambiente de desenvolvimento esteja limpo, isolado, com todas as bibliotecas necessárias funcionando e pronto para acelerar o treinamento na GPU.

No `Passo01`, o objetivo foi:
1. Configurar um ambiente virtual Python dedicado (`.venv`).
2. Instalar as bibliotecas base do projeto (`torch` com CUDA, `tiktoken` e `matplotlib`).
3. Validar as versões e a execução real na GPU **RTX 4090 (24 GB)**.
4. Deixar o script `passo01.py` limpo e completo.
5. Organizar e padronizar a documentação (`README.md` e `README2.md`).

---

## 2. Estrutura final da pasta `Passo01`

```text
C:\Repo2026\MeuPriLLM\Passo01\
├── .venv\         # Ambiente virtual Python isolado (Python 3.12.10 + pacotes instalados)
├── passo01.py     # Script de verificação das bibliotecas e da GPU (CUDA)
├── README.md      # Guia objetivo de instalação e execução
└── README2.md     # Este documento, com o detalhamento completo de tudo o que fizemos
```

---

## 3. Passo a passo detalhado do que foi feito

### Etapa A — Criação e ativação do ambiente virtual (`.venv`)

Um **ambiente virtual** cria uma cópia isolada do ambiente Python dentro da própria pasta do projeto. Ele evita misturar bibliotecas deste projeto com o Python global do sistema ou com outros projetos que precisem de versões diferentes dos mesmos pacotes.

1. **Criação do ambiente:**
   ```powershell
   python -m venv .venv
   ```
   Esse comando criou a pasta `.venv` usando o **Python 3.12.10** com a seguinte estrutura principal:
   - `.venv\Scripts\` — executáveis e scripts de ativação (`python.exe`, `Activate.ps1`, etc.).
   - `.venv\Lib\site-packages\` — onde as bibliotecas instaladas ficam armazenadas.
   - `.venv\pyvenv.cfg` — arquivo de configuração que aponta para o interpretador base.

2. **Liberação de scripts no PowerShell (quando necessário):**
   O Windows PowerShell bloqueia por padrão a execução de arquivos `.ps1`. Para permitir a ativação do ambiente virtual apenas para o seu usuário, usa-se uma única vez:
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   ```

3. **Ativação do ambiente:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   Quando ativado corretamente, o PowerShell ajusta a variável `PATH` da sessão atual para priorizar `.venv\Scripts\` e exibe o prefixo `(.venv)` no prompt:
   ```text
   (.venv) PS C:\Repo2026\MeuPriLLM\Passo01>
   ```

> **Detalhe prático observado no terminal:** no Windows PowerShell, clicar dentro da janela ativa o modo **Selecionar** (a barra de título passa a mostrar `Selecionar ...` e aparece um bloco branco). Enquanto estiver nesse modo, o terminal pausa a digitação; basta apertar **Esc** para voltar ao normal.

---

### Etapa B — Diagnóstico inicial do ambiente

Antes de instalar qualquer biblioteca, verificamos o estado inicial do `.venv`:

1. **Pacotes instalados inicialmente** (`python -m pip list`): apenas `pip 25.0.1`.
2. **Primeira execução do `passo01.py`:**
   ```text
   torch        ❌ NOT INSTALLED  ->  pip install torch
   tiktoken     ❌ NOT INSTALLED  ->  pip install tiktoken
   matplotlib   ❌ NOT INSTALLED  ->  pip install matplotlib
   ```
   Isso confirmou que o ambiente virtual estava isolado e pronto para receber as dependências.

---

### Etapa C — O bloqueio do `pip.exe` pelo Controle de Aplicativo

Ao tentar rodar `pip install ...` diretamente, o Windows retornou:

```text
Falha na execução do programa 'pip.exe': Uma política de Controle de Aplicativo bloqueou este arquivo
```

#### Por que isso aconteceu?
O executável auxiliar `.venv\Scripts\pip.exe` gerado na criação do `.venv` não possui assinatura digital, sendo bloqueado pela política de **Controle de Aplicativo** do Windows.

#### Como resolvemos?
Passamos a chamar o `pip` como módulo pelo próprio `python.exe` (que é assinado e autorizado):

```powershell
python -m pip install ...
```

Além de evitar o bloqueio sem mexer em nenhuma configuração de segurança do Windows, `python -m pip` é a forma oficialmente recomendada pelo Python.

---

### Etapa D — Troca do PyTorch CPU para PyTorch com CUDA (RTX 4090)

1. **O que aconteceu na primeira instalação:**
   Ao rodar `python -m pip install torch tiktoken matplotlib` (usando o repositório padrão PyPI), o Windows instalou o PyTorch compilado **apenas para CPU** (`torch 2.15.0`, sem sufixo `+cu...`). Quando testamos `torch.cuda.is_available()`, o resultado foi `CUDA: False`.

2. **Confirmação da GPU disponível:**
   Rodamos `nvidia-smi` e confirmamos o hardware disponível:
   - **GPU:** `NVIDIA GeForce RTX 4090` (`24 GB` de VRAM)
   - **Driver NVIDIA:** `616.56` (suporte até CUDA `13.4`)

3. **Instalação do PyTorch com suporte a CUDA 12.8:**
   Removemos a versão CPU e instalamos o PyTorch compilado para CUDA 12.8 a partir do índice oficial do PyTorch:
   ```powershell
   python -m pip uninstall -y torch
   python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```
   Isso instalou o pacote `torch 2.11.0+cu128` (e ajustou `setuptools` para `78.1.0`, conforme exigido pela dependência `setuptools<82` do pacote).

---

### Etapa E — Bibliotecas instaladas no ambiente final

| Biblioteca principal | Versão final | Papel no projeto | Principais dependências trazidas |
| --- | --- | --- | --- |
| **`torch`** (PyTorch) | `2.11.0+cu128` | Operações com tensores na GPU (CUDA 12.8), cálculo automático de gradientes (`autograd`), construção e treinamento da rede neural (LLM). | `sympy`, `networkx`, `Jinja2`, `filelock`, `fsspec`, `typing_extensions` |
| **`tiktoken`** | `0.14.0` | Tokenizador BPE compatível com GPT-2; converte texto em sequências numéricas (tokens) e faz o caminho inverso. | `regex`, `requests`, `urllib3`, `certifi`, `charset-normalizer`, `idna` |
| **`matplotlib`** | `3.11.2` | Criação de gráficos para acompanhar a evolução do treinamento (ex.: curva de perda / *loss*). | `numpy` (`2.5.5`), `pillow`, `contourpy`, `cycler`, `fonttools`, `kiwisolver`, `pyparsing`, `python-dateutil` |

---

### Etapa F — Limpeza e melhoria do `passo01.py`

Atualizamos o `passo01.py` para ficar limpo, em português e ainda mais útil:
- Removemos comentários antigos que não faziam parte da execução local.
- Atualizamos a dica de instalação para `python -m pip install <pacote>`.
- Adicionamos a verificação automática de CUDA/GPU ao final do script:

```python
from importlib.metadata import version

for pkg in ["torch", "tiktoken", "matplotlib"]:
    try:
        print(f"{pkg:<12} {version(pkg)}")
    except Exception:
        print(f"{pkg:<12} ❌ NOT INSTALLED  ->  python -m pip install {pkg}")

try:
    import torch

    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"{'cuda':<12} ✅ {torch.version.cuda} ({gpu} — {vram_gb:.1f} GB)")
    else:
        print(f"{'cuda':<12} ⚠️  Indisponível (rodando em CPU)")
except ImportError:
    pass
```

#### Como cada parte funciona:
- **`importlib.metadata.version`**: lê rapidamente a versão instalada de cada biblioteca nos metadados do ambiente.
- **`try / except`**: garante uma saída amigável caso algum pacote esteja faltando.
- **`f"{pkg:<12} ..."`**: alinha os nomes à esquerda em 12 caracteres para formar uma tabela limpa no terminal.
- **`torch.cuda.is_available()` / `get_device_name(0)` / `get_device_properties(0)`**: confirma se o PyTorch consegue usar a GPU e mostra a versão do CUDA, o nome da placa e a VRAM total em GB.

---

### Etapa G — Validação final (script + cálculo real na RTX 4090)

1. **Execução do `passo01.py`:**
   ```text
   torch        2.11.0+cu128
   tiktoken     0.14.0
   matplotlib   3.11.2
   cuda         ✅ 12.8 (NVIDIA GeForce RTX 4090 — 24.0 GB)
   ```

2. **Teste prático de computação na GPU + importação das demais bibliotecas:**
   Executamos uma multiplicação de matrizes `512 × 512` diretamente na GPU (`cuda:0`) junto com a importação de `tiktoken` e `matplotlib`:
   ```text
   GPU matmul OK: torch.Size([512, 512]) cuda:0
   tiktoken OK: tiktoken
   matplotlib OK: 3.11.2
   ```
   Isso comprovou que não apenas a GPU é detectada, mas que cálculos reais em PyTorch executam normalmente na **RTX 4090**.

---

### Etapa H — Organização da documentação (`README.md` e `README2.md`)

- Corrigimos a formatação Markdown quebrada do `README.md` (linhas em branco duplicadas e espaços especiais).
- Padronizamos os nomes (`Passo01` e `passo01.py`) e removemos referências externas desnecessárias.
- Documentamos a instalação com `python -m pip` e PyTorch CUDA 12.8, além das soluções para `ExecutionPolicy`, bloqueio do `pip.exe` e troca de PyTorch CPU para CUDA.
- Registramos todo o histórico técnico neste `README2.md`.

---

## 4. Checklist final — `Passo01` 100% pronto

- [x] Ambiente virtual `.venv` criado com Python `3.12.10`
- [x] Bloqueio do `pip.exe` resolvido com `python -m pip`
- [x] `torch 2.11.0+cu128`, `tiktoken 0.14.0` e `matplotlib 3.11.2` instalados
- [x] GPU **NVIDIA GeForce RTX 4090 (24.0 GB)** reconhecida e validada com cálculo real em `cuda:0`
- [x] `passo01.py` limpo, atualizado e validado
- [x] `README.md` e `README2.md` revisados e sincronizados com o ambiente final
