import numpy as np

from gpt import GPT, AdamW
from medir_velocidad import un_paso
from tensor import a_cpu

# Dos microlotes deben producir la misma actualización que juntarlos.
def modelo():
    return GPT(11, contexto=4, d=8, capas=1, cabezas=2)

a, b = modelo(), modelo()
azar = np.random.default_rng(7)
optim = AdamW(a.parametros())
error = un_paso(a, optim, 1, azar, acumular=2)
assert optim.paso_n == 1

azar = np.random.default_rng(7)
pares = [(azar.integers(11, size=(1, 4)), azar.integers(11, size=(1, 4)))
         for _ in range(2)]
x, y = (np.concatenate(partes) for partes in zip(*pares))
perdida = b.perdida(x, y)
perdida.backward()
np.testing.assert_allclose(error, a_cpu(perdida.datos), rtol=1e-6)
for p, q in zip(a.parametros(), b.parametros()):
    np.testing.assert_allclose(a_cpu(p.grad), a_cpu(q.grad), atol=1e-6)
print("Acumulación y promedio correctos")
