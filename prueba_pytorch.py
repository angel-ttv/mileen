"""El Jarvis de PyTorch (jarvis_pt/) es la MISMA red que el de Mileen:
mismas respuestas, misma pérdida, y se guarda/carga sin perder nada.
(Si no tienes PyTorch instalado, esta prueba se salta.)"""
import os
import tempfile

import numpy as np

try:
    import torch
except ImportError:
    print("⏭️ Sin PyTorch: me salto la prueba")
    raise SystemExit(0)

from gpt import GPT
from jarvis_pt.modelo import JarvisGPT
from tensor import a_cpu

rng = np.random.default_rng(1)
m = GPT(300, contexto=32, d=64, capas=3, cabezas=4, semilla=5)
for p in m.parametros():   # que normas y sesgos no sean 1 y 0
    p.datos = p.datos + type(p.datos)(rng.normal(0, 0.05, p.datos.shape)
                                      .astype(np.float32))
carpeta = tempfile.mkdtemp()
ruta = os.path.join(carpeta, "m.npz")
m.guardar(ruta)
t = JarvisGPT.desde_npz(ruta).eval()

ids = rng.integers(0, 300, (2, 32))
y = rng.integers(0, 300, (2, 32))
with torch.no_grad():
    calif, perdida = t(torch.tensor(ids), torch.tensor(y))
np.testing.assert_allclose(a_cpu(m(ids).datos), calif.numpy(), atol=1e-4)
np.testing.assert_allclose(float(a_cpu(m.perdida(ids, y).datos)),
                           float(perdida), rtol=1e-5)

ruta2 = os.path.join(carpeta, "m2.npz")
t.guardar_npz(ruta2)
m2 = GPT.cargar(ruta2)
for p, q in zip(m.parametros(), m2.parametros()):
    np.testing.assert_array_equal(a_cpu(p.datos), a_cpu(q.datos))
print("✅ Jarvis en PyTorch = Jarvis en Mileen (respuestas, pérdida y guardado)")
