"""Compara con la generación de ventana completa, token por token."""
import numpy as np

from gpt import GPT
from tensor import MEDIA, a_cpu


class Muestreador:
    def __init__(self, siguientes):
        self.siguientes = iter(siguientes)
        self.probabilidades = []

    def choice(self, vocabulario, *, p):
        assert len(p) == vocabulario
        self.probabilidades.append(p.copy())
        return next(self.siguientes)


class GPTDePrueba(GPT):
    def __init__(self):
        super().__init__(vocabulario=101, contexto=8, d=64, capas=3, cabezas=4)
        self.largos_cache = []

    def _generar_con_cache(self, ids, cache, posicion):
        self.largos_cache.append((posicion, len(ids)))
        return super()._generar_con_cache(ids, cache, posicion)


def referencia(modelo, inicio, siguientes, temperatura, top_k):
    tokens = list(inicio)
    probabilidades = []
    contexto = modelo.config["contexto"]
    for siguiente in siguientes:
        ventana = np.array([tokens[-contexto:]])
        calif = a_cpu(modelo(ventana).datos)[0, -1] / temperatura
        if top_k:
            corte = np.sort(calif)[-min(top_k, len(calif))]
            calif = np.where(calif < corte, -np.inf, calif)
        p = np.exp(calif - calif.max())
        p /= p.sum()
        probabilidades.append(p)
        tokens.append(siguiente)
    return probabilidades


modelo = GPTDePrueba()
for inicio, consulta_cache in [
        ([1, 2, 3], [(0, 3), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1)]),
        (list(range(8)), []),
        (list(range(10)), [])]:
    for top_k in (0, 17):
        modelo.largos_cache.clear()
        siguientes = [11, 12, 13, 14, 15, 16, 17]
        temperatura = 0.8
        azar = Muestreador(siguientes)
        resultado = modelo.generar(inicio, cuantos=20, temperatura=temperatura,
                                   top_k=top_k, parar_en={17}, azar=azar)
        esperado = referencia(modelo, inicio, siguientes, temperatura, top_k)
        consultas = [] if MEDIA else consulta_cache
        assert resultado == inicio + siguientes
        assert modelo.largos_cache == consultas
        for paso, (actual, anterior) in enumerate(zip(azar.probabilidades,
                                                       esperado)):
            if 0 < paso < len(consultas):
                np.testing.assert_array_equal(actual > 0, anterior > 0)
                np.testing.assert_allclose(actual, anterior, rtol=2e-6, atol=1e-8)
            else:
                np.testing.assert_array_equal(actual, anterior)

print("✅ La generación con KV cache coincide con la de ventana completa")
