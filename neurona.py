"""Mileen 0.3: una neurona que aprende sola con descenso de gradiente."""
import random

from vectores import producto_punto


class Neurona:
    def __init__(self, entradas, tasa=0.01, semilla=None):
        azar = random.Random(semilla)
        # Empieza sin saber nada: pesos al azar entre -1 y 1.
        self.pesos = [azar.uniform(-1, 1) for _ in range(entradas)]
        self.sesgo = 0.0
        self.tasa = tasa  # qué tan grande es cada paso (hiperparámetro)

    def predecir(self, x):
        return producto_punto(self.pesos, x) + self.sesgo

    def error(self, x, y):
        return (self.predecir(x) - y) ** 2

    def aprender(self, x, y):
        """Un paso: predice, mide qué tan mal le fue y corrige cada peso."""
        diferencia = self.predecir(x) - y
        # La derivada del error para cada peso es diferencia * x[i]:
        # dice hacia dónde moverlo para que el error baje.
        for i in range(len(self.pesos)):
            self.pesos[i] -= self.tasa * diferencia * x[i]
        self.sesgo -= self.tasa * diferencia
        return diferencia ** 2

    def entrenar(self, datos, vueltas=1000):
        """Repasa todos los ejemplos muchas veces. Regresa el error de cada vuelta."""
        historial = []
        for _ in range(vueltas):
            total = sum(self.aprender(x, y) for x, y in datos)
            historial.append(total / len(datos))
        return historial