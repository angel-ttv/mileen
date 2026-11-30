import math

from modelo import ModeloLenguaje
from tokenizador import Tokenizador

# Pláticas de ejemplo entre Ángel y Jarvis (sus primeros "libros").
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
print(f"Texto: {len(texto)} letras → {len(tokens)} tokens, "
      f"vocabulario de {len(tok.vocabulario)}")

modelo = ModeloLenguaje(len(tok.vocabulario), contexto=3, dimensiones=12,
                        ocultas=32, semilla=4)
historial = modelo.entrenar(
    tokens, vueltas=40, tasa=0.05,
    avisar=lambda v, e: v % 10 == 0 and print(f"  vuelta {v}: error {e:.2f}"))

al_azar = math.log(len(tok.vocabulario))  # error de alguien que adivina
print(f"Error adivinando al azar: {al_azar:.2f} → error final: {historial[-1]:.2f}")
assert historial[-1] < al_azar / 3

salto = tok.codificar("\n")[0]
print("\nJarvis escribe (le damos el inicio y él sigue):")
for inicio in ["Ángel: Jarvis, ¿qué toca", "Jarvis: Va,", "Jarvis: Quiero"]:
    ids = modelo.generar(tok.codificar(inicio), cuantos=40, temperatura=0.6,
                         parar_en={salto})
    print("  " + tok.decodificar(ids).strip())

print("\n✅ Mileen 0.8 funciona: Jarvis escribe sus primeras palabras")