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
