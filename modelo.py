"""Mileen 0.8: un modelo de lenguaje. Adivina la siguiente palabra y escribe.

Es la idea de "predecir el siguiente token" del diagrama del cerebro:
  1. Toma los últimos tokens (el contexto).
  2. Los vuelve vectores (embeddings, 0.7).
  3. Los pasa por una capa oculta (red, 0.5).
  4. Da una probabilidad para cada token posible (softmax, 0.4).
  5. Para escribir, rifa el siguiente token y repite.
(Todavía sin atención: eso es la 0.9. Este diseño es de los primeros modelos
de lenguaje con redes neuronales, de 2003.)
"""
import math
import random

from probabilidad import softmax


class ModeloLenguaje:
    def __init__(self, tamano_vocab, contexto=3, dimensiones=12,
                 ocultas=32, semilla=None):
        self.azar = random.Random(semilla)
        self.v, self.c, self.d, self.o = (tamano_vocab, contexto,
                                          dimensiones, ocultas)
        r = self.azar.uniform
        entrada = contexto * dimensiones
        self.emb = [[r(-0.1, 0.1) for _ in range(dimensiones)]
                    for _ in range(tamano_vocab)]
        self.w1 = [[r(-1, 1) / math.sqrt(entrada) for _ in range(entrada)]
                   for _ in range(ocultas)]
        self.b1 = [0.0] * ocultas
        self.w2 = [[r(-1, 1) / math.sqrt(ocultas) for _ in range(ocultas)]
                   for _ in range(tamano_vocab)]
        self.b2 = [0.0] * tamano_vocab

    def _adelante(self, contexto):
        x = [valor for t in contexto for valor in self.emb[t]]
        h = [math.tanh(sum(w * xi for w, xi in zip(fila, x)) + b)
             for fila, b in zip(self.w1, self.b1)]
        calificaciones = [sum(w * hi for w, hi in zip(fila, h)) + b
                          for fila, b in zip(self.w2, self.b2)]
        return x, h, calificaciones

    def probabilidades(self, contexto, temperatura=1.0):
        return softmax(self._adelante(contexto)[2], temperatura)

    def aprender(self, contexto, siguiente, tasa):
        x, h, calif = self._adelante(contexto)
        p = softmax(calif)
        perdida = -math.log(max(p[siguiente], 1e-12))
        # Error en la salida: probabilidad que dio menos la correcta.
        d_salida = p[:]
        d_salida[siguiente] -= 1
        # Regresar el error a la capa oculta (retropropagación, 0.5).
        d_h = [0.0] * self.o
        for k in range(self.v):
            g = d_salida[k]
            if g == 0:
                continue
            fila = self.w2[k]
            for j in range(self.o):
                d_h[j] += fila[j] * g
                fila[j] -= tasa * g * h[j]
            self.b2[k] -= tasa * g
        d_z = [dh * (1 - hj * hj) for dh, hj in zip(d_h, h)]
        d_x = [0.0] * len(x)
        for j in range(self.o):
            g = d_z[j]
            fila = self.w1[j]
            for i in range(len(x)):
                d_x[i] += fila[i] * g
                fila[i] -= tasa * g * x[i]
            self.b1[j] -= tasa * g
        # Y hasta los embeddings: cada palabra del contexto también aprende.
        for posicion, t in enumerate(contexto):
            vector = self.emb[t]
            for i in range(self.d):
                vector[i] -= tasa * d_x[posicion * self.d + i]
        return perdida

    def ejemplos(self, tokens):
        relleno = [0] * self.c  # token 0 (<?>) como "inicio"
        datos = relleno + tokens
        return [(datos[i:i + self.c], datos[i + self.c])
                for i in range(len(tokens))]

    def entrenar(self, tokens, vueltas=10, tasa=0.05, avisar=None):
        pares = self.ejemplos(tokens)
        historial = []
        for vuelta in range(vueltas):
            self.azar.shuffle(pares)
            perdida = sum(self.aprender(c, s, tasa) for c, s in pares)
            historial.append(perdida / len(pares))
            if avisar:
                avisar(vuelta + 1, historial[-1])
        return historial

    def generar(self, inicio, cuantos=20, temperatura=0.8, parar_en=None):
        tokens = list(inicio)
        for _ in range(cuantos):
            contexto = ([0] * self.c + tokens)[-self.c:]
            p = self.probabilidades(contexto, temperatura)
            siguiente = self.azar.choices(range(self.v), weights=p, k=1)[0]
            tokens.append(siguiente)
            if parar_en is not None and siguiente in parar_en:
                break
        return tokens