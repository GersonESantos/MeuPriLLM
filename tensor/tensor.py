import torch

# 1. Escalar (0D) - um único número
escalar = torch.tensor(7)
print("Escalar:", escalar, "| Dimensões:", escalar.ndim, "| Shape:", escalar.shape)

# 2. Vetor (1D) - uma lista de números
vetor = torch.tensor([1, 2, 3])
print("\nVetor:", vetor, "| Dimensões:", vetor.ndim, "| Shape:", vetor.shape)

# 3. Matriz (2D) - linhas e colunas (ex.: um lote de frases tokenizadas)
matriz = torch.tensor([
    [10, 20, 30],
    [40, 50, 60]
])
print("\nMatriz:\n", matriz)
print("Dimensões:", matriz.ndim, "| Shape:", matriz.shape)  # (2 linhas, 3 colunas)

# 4. Tensor 3D - pilha de matrizes (ex.: lote, tokens, dimensão do embedding)
tensor_3d = torch.randn(2, 3, 4)  # valores aleatórios
print("\nTensor 3D Shape:", tensor_3d.shape, "| Dimensões:", tensor_3d.ndim)

# 5. Manipulações básicas muito comuns em IA
# Mudar o formato (reshape) sem alterar os dados
matriz_reorganizada = matriz.reshape(3, 2)
print("\nMatriz reorganizada (3x2):\n", matriz_reorganizada)

# Multiplicação de matrizes (operação central em redes neurais)
resultado = matriz @ matriz_reorganizada
print("\nMultiplicação (2x3 @ 3x2 = 2x2):\n", resultado)

# Mover para a GPU (se houver uma disponível)
device = "cuda" if torch.cuda.is_available() else "cpu"
tensor_gpu = matriz.to(device)
print("\nDispositivo atual do tensor:", tensor_gpu.device)