import os
import tempfile

from tokenizador import Tokenizador

# Texto de entrenamiento: así le habla Ángel a Jarvis.
texto = """
Jarvis, ¿qué tengo que hacer hoy? Hoy te toca trabajar en la tarde y en la
noche estudiar Mileen. Jarvis, recuérdame que tengo que tomar agua. Claro,
te recuerdo tomar agua cada hora. Jarvis, ¿qué sigue en Mileen? Sigue el
tokenizador, para que pueda leer tus palabras. Jarvis, ya me cansé de
estudiar. Va, descansa diez minutos y luego seguimos. Quiero que mi IA
aprenda a hablar como yo. Para que aprenda a hablar, primero tiene que leer
mucho texto en español. ¿Qué tengo que hacer mañana? Mañana te toca
trabajar en la mañana y en la noche seguimos con Mileen.
""" * 3

t = Tokenizador().entrenar(texto, tamano=200)
print(f"Vocabulario: {len(t.vocabulario)} piezas")

frase = "Jarvis, ¿qué tengo que estudiar hoy?"
piezas = t.piezas(frase)
tokens = t.codificar(frase)
print(f"Frase:  {frase}")
print(f"Piezas: {piezas}")
print(f"Tokens: {tokens}")
print(f"Letras: {len(frase)} → tokens: {len(tokens)}")

# 1. Ida y vuelta: no se pierde nada.
assert t.decodificar(tokens) == frase
# 2. Comprime: menos tokens que letras.
assert len(tokens) < len(frase)
# 3. Aprendió piezas comunes de tu texto.
assert " Jarvis" in t.vocabulario or "Jarvis" in t.vocabulario
# 4. Letras que nunca vio no truenan: salen como desconocidas.
assert t.codificar("ñ")[0] >= 0 and t.codificar("😀") == [0]

# 5. Guardar y cargar.
ruta = os.path.join(tempfile.gettempdir(), "tokenizador_jarvis.json")
t.guardar(ruta)
t2 = Tokenizador.cargar(ruta)
assert t2.codificar(frase) == tokens

print("✅ Mileen 0.6 funciona: Jarvis ya puede leer palabras")