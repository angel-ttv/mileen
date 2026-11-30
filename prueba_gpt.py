import math
import os
import tempfile

import numpy as np

from gpt import GPT, entrenar
from tensor import Tensor, a_cpu, capa_norma, embedding, entropia_cruzada, parametro
from tokenizador import Tokenizador

# ---------------------------------------------------------------------------
# 1. Las derivadas automáticas dan lo mismo que mover un poquito cada número
# ---------------------------------------------------------------------------
rng = np.random.default_rng(0)


def revisar(nombre, construir, entradas):
    """construir(*tensores) -> Tensor escalar. Compara autograd vs numérica."""
    for t in entradas:
        t.grad = None
    construir(*entradas).backward()
    for t in entradas:
        datos = a_cpu(t.datos).astype(np.float64)
        for _ in range(3):
            idx = tuple(rng.integers(0, s) for s in datos.shape)
            original = float(datos[idx])
            datos[idx] = original + 1e-3
            t.datos = Tensor(datos).datos
            arriba = float(a_cpu(construir(*entradas).datos))
            datos[idx] = original - 1e-3
            t.datos = Tensor(datos).datos
            abajo = float(a_cpu(construir(*entradas).datos))
            datos[idx] = original
            t.datos = Tensor(datos).datos
            numerica = (arriba - abajo) / 2e-3
            auto = float(a_cpu(t.grad)[idx])
            assert abs(numerica - auto) < 2e-2 * max(1, abs(numerica)), \
                (nombre, numerica, auto)
    print(f"  ✅ {nombre}")


def p(*forma):
    return parametro(rng.normal(0, 1, forma))


print("Revisando derivadas automáticas:")
revisar("suma y multiplicación", lambda a, b: ((a + b) * a).suma(), [p(3, 4), p(4)])
revisar("matrices en lote", lambda a, b: (a @ b).suma(), [p(2, 3, 4), p(4, 5)])
revisar("softmax", lambda a, b: (a.softmax() * b).suma(), [p(2, 5), p(2, 5)])
revisar("gelu", lambda a: (a.gelu() * a).suma(), [p(4, 3)])
revisar("reformar y trasponer",
        lambda a, b: (a.reformar(2, 3, 2).trasponer(0, 2, 1) * b).suma(),
        [p(3, 4), p(2, 2, 3)])
revisar("capa de norma", lambda x, g, b: (capa_norma(x, g, b) * x).suma(),
        [p(3, 6), p(6), p(6)])
ids = np.array([[1, 3, 1]])
revisar("embedding", lambda t: (embedding(t, ids) * embedding(t, ids)).suma(),
        [p(5, 4)])
objetivos = np.array([0, 2, 1])
revisar("entropía cruzada", lambda c: entropia_cruzada(c, objetivos), [p(3, 4)])
chico = GPT(vocabulario=11, contexto=6, d=8, capas=2, cabezas=2, semilla=1)
x = np.array([[1, 2, 3, 4, 5]])
y = np.array([[2, 3, 4, 5, 6]])
revisar("GPT completo", lambda *_: chico.perdida(x, y),
        [chico.parametros()[4], chico.parametros()[-2]])

# ---------------------------------------------------------------------------
# 2. Un GPT chiquito aprende las pláticas de Jarvis
# ---------------------------------------------------------------------------
texto = """Ángel: Jarvis, ¿qué toca hoy?
Jarvis: Hoy toca trabajar en la tarde y estudiar Mileen en la noche.
Ángel: Jarvis, ya me cansé.
Jarvis: Va, descansa diez minutos y luego seguimos con Mileen.
Ángel: Jarvis, ¿qué sigue en Mileen?
Jarvis: Sigue la versión 1.0, un GPT completo hecho por nosotros.
Ángel: Jarvis, recuérdame tomar agua.
Jarvis: Claro, te recuerdo tomar agua cada hora.
Ángel: Jarvis, ¿qué quieres ser?
Jarvis: Quiero ser tu asistente y aprender a hablar como tú.
""" * 4
tok = Tokenizador().entrenar(texto, tamano=150)
tokens = tok.codificar(texto)
modelo = GPT(vocabulario=len(tok.vocabulario), contexto=32, d=48, capas=2,
             cabezas=4, semilla=3)
print(f"\nGPT de prueba: {modelo.cuantos_parametros():,} parámetros")
historial = entrenar(modelo, tokens, pasos=300, lote=8, tasa=3e-3,
                     avisar_cada=100)
print(f"Error al azar: {math.log(len(tok.vocabulario)):.2f} → final: "
      f"{sum(historial[-20:]) / 20:.2f}")
assert sum(historial[-20:]) / 20 < 0.5

salto = tok.codificar("\n")[0]
inicio = tok.codificar("Ángel: Jarvis, ¿qué quieres ser?\nJarvis:")
respuesta = modelo.generar(inicio, cuantos=40, temperatura=0.3, parar_en={salto},
                           azar=np.random.default_rng(1))
print("Jarvis:", tok.decodificar(respuesta[len(inicio):]).strip())

# 3. Guardar y cargar da el mismo modelo
ruta = os.path.join(tempfile.gettempdir(), "jarvis_prueba.npz")
modelo.guardar(ruta)
otra = GPT.cargar(ruta)
assert abs(float(a_cpu(modelo.perdida(np.array([tokens[:32]]), np.array([tokens[1:33]])).datos))
           - float(a_cpu(otra.perdida(np.array([tokens[:32]]), np.array([tokens[1:33]])).datos))) < 1e-5

print("\n✅ Mileen 1.0 funciona: un GPT completo, hecho desde cero")