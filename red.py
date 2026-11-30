"""Mileen 0.5: una red neuronal de varias capas que aprende sola.

Usa todo lo anterior:
  - matrices.py   -> cada capa es una matriz de pesos (lección 2)
  - derivadas     -> retropropagación: el error viaja de regreso (lección 3)
  - probabilidad  -> la salida es la probabilidad de "sí" (lección 4)
"""
import math
import random

from matrices import matriz_por_vector
from probabilidad import sigmoide


class Capa:
    def __init__(self, entradas, salidas, activacion, azar):
        # Una fila de pesos por neurona (lección 2: fila = neurona).
        limite = 1 / math.sqrt(entradas)
        self.pesos = [[azar.uniform(-limite, limite) for _ in range(entradas)]
                      for _ in range(salidas)]
        self.sesgos = [0.0] * salidas
        self.activacion = activacion  # "tanh" (capas de adentro) o "sigmoide"

    def adelante(self, x):
        """Pasa los datos por la capa y recuerda lo que vio (para aprender)."""
        self.entrada = x
        z = [s + b for s, b in zip(matriz_por_vector(self.pesos, x),
                                   self.sesgos)]
        if self.activacion == "tanh":
            self.salida = [math.tanh(v) for v in z]
        else:
            self.salida = [sigmoide(v) for v in z]
        return self.salida


class Red:
    """capas=[3, 4, 1]: 3 entradas, 4 neuronas ocultas, 1 salida (sí/no)."""

    def __init__(self, capas, tasa=0.1, semilla=None):
        azar = random.Random(semilla)
        self.tasa = tasa
        self.capas = []
        for i in range(len(capas) - 1):
            ultima = i == len(capas) - 2
            self.capas.append(Capa(capas[i], capas[i + 1],
                                   "sigmoide" if ultima else "tanh", azar))

    def predecir(self, x):
        """Los datos viajan capa por capa hasta la respuesta."""
        for capa in self.capas:
            x = capa.adelante(x)
        return x

    def aprender(self, x, y):
        """Un ejemplo: ir hacia adelante, medir el error y regresarlo."""
        salida = self.predecir(x)
        # Qué tan mal le fue a cada neurona de la última capa.
        deltas = [p - t for p, t in zip(salida, y)]
        perdida = -sum(t * math.log(min(max(p, 1e-9), 1 - 1e-9))
                       + (1 - t) * math.log(min(max(1 - p, 1e-9), 1 - 1e-9))
                       for p, t in zip(salida, y))

        # Retropropagación: de la última capa hacia la primera.
        for indice in range(len(self.capas) - 1, -1, -1):
            capa = self.capas[indice]
            # Culpa que le toca a cada entrada de esta capa (antes de mover).
            culpa = [sum(capa.pesos[n][e] * deltas[n]
                         for n in range(len(deltas)))
                     for e in range(len(capa.entrada))]
            # Mover pesos y sesgos para que el error baje (lección 3).
            for n, delta in enumerate(deltas):
                for e, valor in enumerate(capa.entrada):
                    capa.pesos[n][e] -= self.tasa * delta * valor
                capa.sesgos[n] -= self.tasa * delta
            if indice > 0:
                anterior = self.capas[indice - 1]
                # Derivada de tanh: 1 - salida².
                deltas = [c * (1 - s * s)
                          for c, s in zip(culpa, anterior.salida)]
        return perdida

    def entrenar(self, datos, vueltas=1000):
        historial = []
        for _ in range(vueltas):
            total = sum(self.aprender(x, y) for x, y in datos)
            historial.append(total / len(datos))
        return historial