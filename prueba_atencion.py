import math

from atencion import Transformer
from tokenizador import Tokenizador

texto = """Ángel: Jarvis, ¿qué toca hoy?
Jarvis: Hoy toca trabajar en la tarde y estudiar Mileen en la noche.
Ángel: Jarvis, ya me cansé.
Jarvis: Va, descansa diez minutos y luego seguimos con Mileen.
Ángel: Jarvis, ¿qué sigue en Mileen?
Jarvis: Sigue la atención, para que entienda mejor tus palabras.
Ángel: Jarvis, recuérdame tomar agua.
Jarvis: Claro, te recuerdo tomar agua cada hora.
Ángel: Jarvis, ¿qué toca mañana?
Jarvis: Mañana toca trabajar en la mañana y estudiar Mileen en la noche.
Ángel: Jarvis, ¿qué quieres ser?
Jarvis: Quiero ser tu asistente y aprender a hablar como tú.
"""
tok = Tokenizador().entrenar(texto, tamano=160)
tokens = tok.codificar(texto)

# 1. Comprobar que las derivadas están bien (con un modelo chiquito):
#    mover un peso un poquito y ver si el error cambia lo que dijimos.
chico = Transformer(len(tok.vocabulario), largo=6, dimensiones=4, semilla=1)
muestra = tokens[:7]
_, g = chico.gradientes(muestra[:-1], muestra[1:])
for nombre, fila, col in [("wq", 1, 2), ("wk", 0, 3), ("wv", 2, 1),
                          ("wo", 3, 0), ("emb", muestra[2], 1), ("pos", 4, 2)]:
    m = chico.parametros()[nombre]
    original = m[fila][col]
    m[fila][col] = original + 1e-5
    arriba = chico.perdida(muestra[:-1], muestra[1:])
    m[fila][col] = original - 1e-5
    abajo = chico.perdida(muestra[:-1], muestra[1:])
    m[fila][col] = original
    numerica = (arriba - abajo) / 2e-5
    assert abs(numerica - g[nombre][fila][col]) < 1e-6, (nombre, numerica,
                                                         g[nombre][fila][col])
print("✅ Derivadas de la atención comprobadas")

# 2. Entrenar a Jarvis con atención
jarvis = Transformer(len(tok.vocabulario), largo=16, dimensiones=16, semilla=2)
historial = jarvis.entrenar(
    tokens, vueltas=150, tasa=0.1, paso=4,
    avisar=lambda v, e: v % 30 == 0 and print(f"  vuelta {v}: error {e:.2f}"))
print(f"Error adivinando al azar: {math.log(len(tok.vocabulario)):.2f} "
      f"→ error final: {historial[-1]:.2f}")
assert historial[-1] < 0.6

salto = tok.codificar("\n")[0]
print("\nJarvis escribe con atención:")
for inicio in ["Ángel: Jarvis, ¿qué quieres ser?\nJarvis:",
               "Ángel: Jarvis, ¿qué sigue en Mileen?\nJarvis:",
               "Ángel: Jarvis, ya me cansé.\nJarvis:"]:
    ids = jarvis.generar(tok.codificar(inicio), cuantos=45, temperatura=0.1, parar_en={salto})
    print("  " + tok.decodificar(ids).strip().replace("\n", "  →  "))

# 3. ¿A qué le pone atención?
contexto = tok.codificar("Ángel: Jarvis, ¿qué sigue en Mileen?\nJarvis:")
pesos = jarvis.a_que_pone_atencion(contexto)
piezas = [tok.vocabulario[t] for t in contexto[-jarvis.t:]]
top = sorted(zip(pesos, piezas), reverse=True)[:3]
print("\nPara empezar a contestar '¿qué sigue en Mileen?', Jarvis miró sobre todo a:")
for peso, pieza in top:
    print(f"  {pieza.strip()!r:>14}  {peso:.0%}")

print("\n✅ Mileen 0.9 funciona: Jarvis tiene atención")