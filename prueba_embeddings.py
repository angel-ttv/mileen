import random

from embeddings import Embeddings, similitud_coseno
from tokenizador import Tokenizador

# Frases de cómo le habla Ángel a Jarvis, armadas con plantillas.
azar = random.Random(7)
dias = ["lunes", "martes", "jueves", "viernes"]
acciones = ["estudiar", "programar", "practicar"]
comidas = ["tacos", "tortas", "pizza"]
frases = []
for _ in range(120):
    d, a, c = azar.choice(dias), azar.choice(acciones), azar.choice(comidas)
    frases.append(azar.choice([
        f"el {d} voy a {a} en la noche.",
        f"Jarvis, el {d} quiero {a} Mileen.",
        f"hoy quiero comer {c} con salsa.",
        f"Jarvis, se me antojan unos {c} ricos.",
        f"recuérdame {a} el {d}.",
    ]))
texto = " ".join(frases)

tok = Tokenizador().entrenar(texto, tamano=300)
tokens = tok.codificar(texto)
emb = Embeddings(len(tok.vocabulario), dimensiones=16, semilla=1)
emb.entrenar(tokens, ventana=2, negativos=4, vueltas=15, tasa=0.05)


def v(palabra):
    ids = tok.codificar(" " + palabra)
    assert len(ids) == 1, f"'{palabra}' quedó partido: {tok.piezas(' ' + palabra)}"
    return emb.vector(ids[0])


lunes_martes = similitud_coseno(v("lunes"), v("martes"))
lunes_tacos = similitud_coseno(v("lunes"), v("tacos"))
tacos_pizza = similitud_coseno(v("tacos"), v("pizza"))
estudiar_programar = similitud_coseno(v("estudiar"), v("programar"))
print(f"lunes ↔ martes:        {lunes_martes:.2f}")
print(f"tacos ↔ pizza:         {tacos_pizza:.2f}")
print(f"estudiar ↔ programar:  {estudiar_programar:.2f}")
print(f"lunes ↔ tacos:         {lunes_tacos:.2f}   ← no se parecen")

id_tacos = tok.codificar(" tacos")[0]
cercanos = [tok.vocabulario[t].strip() for t, _ in emb.mas_parecidos(id_tacos, 3)]
print(f"Lo más parecido a 'tacos': {cercanos}")

assert lunes_martes > lunes_tacos
assert tacos_pizza > lunes_tacos
assert estudiar_programar > lunes_tacos
print("✅ Mileen 0.7 funciona: Jarvis entiende qué palabras se parecen")