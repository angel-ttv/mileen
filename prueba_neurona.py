from neurona import Neurona

# 1. Aprender a duplicar (como la primera noche)
n = Neurona(entradas=1, tasa=0.01, semilla=1)
datos = [([1], 2), ([2], 4), ([3], 6), ([4], 8)]
historial = n.entrenar(datos, vueltas=2000)
assert abs(n.pesos[0] - 2) < 0.01, n.pesos
assert abs(n.predecir([10]) - 20) < 0.1
assert historial[-1] < historial[0]  # el error bajó
print(f"Duplicar: peso = {n.pesos[0]:.3f}, 10 → {n.predecir([10]):.2f}")

# 2. Mayamind: descubrir solita los pesos del cenote [8, 5, 1]
#    viendo solo turistas y la calificación que le dieron.
turistas = [[9, 2, 6], [1, 9, 2], [5, 5, 5], [2, 1, 9], [7, 3, 0], [0, 8, 4]]
datos = [(t, 8 * t[0] + 5 * t[1] + 1 * t[2]) for t in turistas]
cenote = Neurona(entradas=3, tasa=0.002, semilla=2)
historial = cenote.entrenar(datos, vueltas=5000)
aprendidos = [round(p, 1) for p in cenote.pesos]
print(f"Cenote: pesos aprendidos = {aprendidos} (los reales son [8, 5, 1])")
print(f"Error: al inicio {historial[0]:.1f} → al final {historial[-1]:.4f}")
assert historial[-1] < 0.01
print("✅ Mileen 0.3 funciona: la neurona aprende sola")