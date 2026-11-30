"""Mileen 0.7: embeddings. Cada token se vuelve un vector con significado.

Idea (word2vec, "skip-gram"): las palabras que aparecen en los mismos
lugares significan cosas parecidas. "lunes" y "martes" salen en frases como
"el ___ voy a estudiar", así que terminan con vectores parecidos, igual que
la manzana y la pera de la lección 1.
"""
import math
import random

from probabilidad import sigmoide
from vectores import producto_punto


def similitud_coseno(a, b):
    """Qué tan parecidos son dos vectores, de -1 a 1 (la versión "justa"
    del producto punto: no le importa si los números son grandes)."""
    largo_a = math.sqrt(producto_punto(a, a))
    largo_b = math.sqrt(producto_punto(b, b))
    if largo_a == 0 or largo_b == 0:
        return 0.0
    return producto_punto(a, b) / (largo_a * largo_b)


class Embeddings:
    def __init__(self, tamano_vocab, dimensiones=16, semilla=None):
        self.azar = random.Random(semilla)
        self.dimensiones = dimensiones
        # Tabla principal: una fila (vector) por token. Esto es lo que se usa.
        self.tabla = [[self.azar.uniform(-0.5, 0.5) / dimensiones
                       for _ in range(dimensiones)]
                      for _ in range(tamano_vocab)]
        # Tabla de apoyo para entrenar ("cómo se ve un token como vecino").
        self._contexto = [[0.0] * dimensiones for _ in range(tamano_vocab)]

    def vector(self, token):
        return self.tabla[token]

    def _paso(self, centro, otro, etiqueta, tasa):
        """etiqueta 1: 'otro' sí salió cerca de 'centro'; 0: no (al azar)."""
        v, c = self.tabla[centro], self._contexto[otro]
        p = sigmoide(producto_punto(v, c))
        g = tasa * (p - etiqueta)  # la misma regla de siempre (lección 3)
        for i in range(self.dimensiones):
            v_i = v[i]
            v[i] -= g * c[i]
            c[i] -= g * v_i

    def entrenar(self, tokens, ventana=2, negativos=4, vueltas=30, tasa=0.05):
        """Recorre el texto: cada token aprende quiénes son sus vecinos."""
        n = len(self.tabla)
        for _ in range(vueltas):
            for i, centro in enumerate(tokens):
                inicio, fin = max(0, i - ventana), min(len(tokens), i + ventana + 1)
                for j in range(inicio, fin):
                    if j == i:
                        continue
                    self._paso(centro, tokens[j], 1, tasa)
                    for _ in range(negativos):
                        self._paso(centro, self.azar.randrange(n), 0, tasa)

    def mas_parecidos(self, token, cuantos=5):
        v = self.tabla[token]
        puntajes = [(similitud_coseno(v, otro), t)
                    for t, otro in enumerate(self.tabla) if t != token]
        puntajes.sort(reverse=True)
        return [(t, round(s, 2)) for s, t in puntajes[:cuantos]]