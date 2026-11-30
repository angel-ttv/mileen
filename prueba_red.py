from probabilidad import Decisor
from red import Red

# Jarvis: "¿Te recuerdo tomar agua?"
#   [¿hace calor?, ¿hiciste ejercicio?]
#   Si pasó UNA de las dos → sí, te recuerdo.
#   Si pasaron LAS DOS → no, porque cuando entrenas con calor ya traes tu
#   botella. Si no pasó ninguna → no.
# (En IA este problema se llama XOR, y es famoso por una razón...)
datos = [([0, 0], 0), ([1, 0], 1), ([0, 1], 1), ([1, 1], 0)]

# 1. Una sola neurona NO puede aprenderlo.
sola = Decisor(entradas=2, tasa=0.5, semilla=1)
sola.entrenar(datos, vueltas=3000)
aciertos_sola = sum(sola.decidir(x) == bool(y) for x, y in datos)
print(f"Una neurona sola: {aciertos_sola} de 4")

# 2. Una red con una capa oculta SÍ.
red = Red([2, 4, 1], tasa=0.1, semilla=1)
historial = red.entrenar([(x, [y]) for x, y in datos], vueltas=4000)
aciertos_red = 0
for x, y in datos:
    p = red.predecir(x)[0]
    aciertos_red += (p >= 0.5) == bool(y)
    print(f"  calor={x[0]}, ejercicio={x[1]} → {p:.0%} recordar agua")
print(f"Red de 2 capas: {aciertos_red} de 4")
print(f"Error: al inicio {historial[0]:.2f} → al final {historial[-1]:.3f}")

assert aciertos_sola < 4
assert aciertos_red == 4
print("✅ Mileen 0.5 funciona: una red de varias capas aprende lo que una "
      "neurona sola no puede")