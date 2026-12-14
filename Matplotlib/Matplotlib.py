import matplotlib.pyplot as plt

# Dados de exemplo (ex.: pace em treinos)
km = [1, 2, 3, 4, 5]
tempo_min = [9.8, 19.5, 29.0, 38.7, 48.2]

plt.plot(km, tempo_min, marker="o")
plt.title("Evolução do Tempo por Distância")
plt.xlabel("Distância (km)")
plt.ylabel("Tempo acumulado (min)")
plt.grid(True)
plt.show()