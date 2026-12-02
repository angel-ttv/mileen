"""Pruebas de Mileen 1.8: lineal y atención en una sola operación.

    python prueba_rapida.py

Compara las operaciones nuevas (rápidas) contra hacerlas paso por paso
como antes. Deben dar exactamente lo mismo, ida y regreso (derivadas).
"""
import math

import numpy as np

from tensor import Tensor, a_cpu, atencion_causal, lineal, parametro

azar = np.random.default_rng(0)


def datos(*forma):
    return azar.normal(0, 1, forma).astype(np.float32)


def comparar(nombre, a, b):
    peor = float(np.abs(a_cpu(a) - a_cpu(b)).max())
    assert peor < 1e-4, (nombre, peor)
    return peor


# 1. lineal(x, w, b) == x @ w + b
xd, wd, bd = datos(3, 5, 8), datos(8, 6), datos(6)
x1, w1, b1 = parametro(xd), parametro(wd), parametro(bd)
x2, w2, b2 = parametro(xd), parametro(wd), parametro(bd)
g = datos(3, 5, 6)
nuevo = lineal(x1, w1, b1)
viejo = x2 @ w2 + b2
comparar("lineal ida", nuevo.datos, viejo.datos)
(nuevo * Tensor(g)).suma().backward()
(viejo * Tensor(g)).suma().backward()
for n, a, b in (("x", x1, x2), ("w", w1, w2), ("b", b1, b2)):
    comparar(f"lineal derivada {n}", a.grad, b.grad)
print("  ✅ lineal: igual que x @ w + b (ida y derivadas)")

# 2. atencion_causal == puntajes -> escala -> máscara -> softmax -> mezclar
lote, cabezas, t, hd = 2, 3, 7, 4
mascara = np.triu(np.full((t, t), -1e9, dtype=np.float32), k=1)
qd, kd, vd = datos(lote, cabezas, t, hd), datos(lote, cabezas, t, hd), \
    datos(lote, cabezas, t, hd)
q1, k1, v1 = parametro(qd), parametro(kd), parametro(vd)
q2, k2, v2 = parametro(qd), parametro(kd), parametro(vd)
g = datos(lote, cabezas, t, hd)
nuevo = atencion_causal(q1, k1, v1, Tensor(mascara).datos)
puntajes = (q2 @ k2.trasponer(0, 1, 3, 2)) * (1.0 / math.sqrt(hd))
viejo = (puntajes + Tensor(mascara)).softmax() @ v2
comparar("atención ida", nuevo.datos, viejo.datos)
(nuevo * Tensor(g)).suma().backward()
(viejo * Tensor(g)).suma().backward()
for n, a, b in (("q", q1, q2), ("k", k1, k2), ("v", v1, v2)):
    comparar(f"atención derivada {n}", a.grad, b.grad)
# No se vale ver el futuro: arriba de la diagonal todo es 0
p = a_cpu(nuevo.probabilidades)
assert np.abs(np.triu(p[0, 0], k=1)).max() == 0
print("  ✅ atención: igual que paso por paso, y sin ver el futuro")

print("\n⚡ Mileen 1.8 lista: lineal y atención en una sola operación")
