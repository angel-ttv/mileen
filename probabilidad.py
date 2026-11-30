"""Mileen 0.4: probabilidad. Convertir calificaciones en decisiones."""
import math
import random

from vectores import producto_punto


def normalizar(calificaciones):
    """La versión fácil de la lección 4: divide cada una entre el total."""
    total = sum(calificaciones)
    return [c / total for c in calificaciones]


def softmax(calificaciones, temperatura=1.0):
    """Como normalizar, pero funciona con negativos y exagera al ganador.

    temperatura baja  -> casi siempre el mejor (serio)
    temperatura alta  -> reparte más (creativo)
    """
    escaladas = [c / temperatura for c in calificaciones]
    mayor = max(escaladas)  # truco para que math.exp no explote
    exponenciales = [math.exp(c - mayor) for c in escaladas]
    total = sum(exponenciales)
    return [e / total for e in exponenciales]


def elegir(opciones, probabilidades, azar=random):
    """Rifa una opción según sus probabilidades."""
    return azar.choices(opciones, weights=probabilidades, k=1)[0]


def sigmoide(z):
    """Aplasta cualquier número a una probabilidad entre 0 y 1."""
    return 1 / (1 + math.exp(-z))


class Decisor:
    """Una neurona que contesta SÍ o NO con una probabilidad.

    Es tu red de "sí o no" de hace 5 años, pero escrita en Mileen.
    """

    def __init__(self, entradas, tasa=0.1, semilla=None):
        azar = random.Random(semilla)
        self.pesos = [azar.uniform(-1, 1) for _ in range(entradas)]
        self.sesgo = 0.0
        self.tasa = tasa

    def probabilidad(self, x):
        return sigmoide(producto_punto(self.pesos, x) + self.sesgo)

    def decidir(self, x, umbral=0.5):
        return self.probabilidad(x) >= umbral

    def aprender(self, x, y):
        """y es 1 (sí) o 0 (no). Misma idea que Neurona.aprender."""
        p = self.probabilidad(x)
        diferencia = p - y
        for i in range(len(self.pesos)):
            self.pesos[i] -= self.tasa * diferencia * x[i]
        self.sesgo -= self.tasa * diferencia
        # Error de "qué tan sorprendido quedó": baja hacia 0 al aprender.
        p = min(max(p, 1e-9), 1 - 1e-9)
        return -(y * math.log(p) + (1 - y) * math.log(1 - p))

    def entrenar(self, datos, vueltas=1000):
        historial = []
        for _ in range(vueltas):
            total = sum(self.aprender(x, y) for x, y in datos)
            historial.append(total / len(datos))
        return historial