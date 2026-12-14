import torch
import torch.nn as nn

# 1. Define o dispositivo (usa GPU se disponível)
device = "cuda" if torch.cuda.is_available() else "cpu"

# 2. Cria uma camada linear simples (entrada de 4 valores -> saída de 2)
modelo = nn.Linear(4, 2).to(device)
otimizador = torch.optim.AdamW(modelo.parameters(), lr=0.01)
criterio = nn.MSELoss()

# 3. Dados fictícios (tensores)
x = torch.randn(3, 4, device=device)  # lote de 3 exemplos
alvo = torch.randn(3, 2, device=device)

# 4. Passo de treinamento (forward -> loss -> backward -> step)
previsao = modelo(x)
perda = criterio(previsao, alvo)

otimizador.zero_grad()  # zera gradientes antigos
perda.backward()        # calcula novos gradientes (autograd)
otimizador.step()       # atualiza os pesos do modelo

print(f"Perda: {perda.item():.4f} | Dispositivo: {device}")