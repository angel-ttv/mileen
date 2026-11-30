import random

from probabilidad import Decisor, elegir, normalizar, softmax

# 1. La tarea de la lección 4, ahora con código
p = normalizar([8, 6, 2, 4])
assert [round(x, 2) for x in p] == [0.4, 0.3, 0.1, 0.2]
assert abs(sum(p) - 1) < 1e-9

# 2. Softmax y temperatura
fria = softmax([8, 6, 2, 4], temperatura=0.5)
caliente = softmax([8, 6, 2, 4], temperatura=5)
assert abs(sum(fria) - 1) < 1e-9 and abs(sum(caliente) - 1) < 1e-9
assert fria[0] > caliente[0]  # con frío, el ganador se lleva casi todo
print(f"Temperatura baja:  {[round(x, 2) for x in fria]}")
print(f"Temperatura alta:  {[round(x, 2) for x in caliente]}")
assert elegir(["a", "b"], [1, 0], random.Random(1)) == "a"

# 3. Jarvis aprende: "¿le aviso a Ángel que descanse?"
#    [horas estudiando, ¿ya es muy tarde? (1 sí, 0 no), ¿ya comió? (1 sí, 0 no)]
#    respuesta: 1 = avisar, 0 = no molestar
ejemplos = [
    ([0.5, 0, 1], 0), ([1, 0, 1], 0), ([1.5, 0, 1], 0), ([2, 0, 1], 0),
    ([1, 0, 0], 0), ([2.5, 0, 0], 1), ([3, 0, 0], 1), ([3.5, 0, 1], 1),
    ([4, 0, 1], 1), ([5, 0, 1], 1), ([1, 1, 1], 1), ([0.5, 1, 1], 1),
    ([2, 1, 0], 1), ([1.5, 0, 0], 0),
]
jarvis = Decisor(entradas=3, tasa=0.3, semilla=3)
historial = jarvis.entrenar(ejemplos, vueltas=3000)
aciertos = sum(jarvis.decidir(x) == bool(y) for x, y in ejemplos)
print(f"Jarvis acertó {aciertos} de {len(ejemplos)} ejemplos")
print(f"Error: al inicio {historial[0]:.2f} → al final {historial[-1]:.3f}")
assert aciertos == len(ejemplos)

# Situaciones que NUNCA vio:
for horas, tarde, comio in [(4.5, 0, 0), (0.5, 0, 1), (2, 1, 1)]:
    prob = jarvis.probabilidad([horas, tarde, comio])
    accion = "avisar 🛑" if prob >= 0.5 else "no molestar 👍"
    print(f"  {horas} h, tarde={tarde}, comió={comio} → {prob:.0%} → {accion}")

print("✅ Mileen 0.4 funciona: Jarvis decide con probabilidades")