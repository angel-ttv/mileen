"""Pruebas de Mileen 1.6: crecer a lo ancho y lotes acumulados.

    python prueba_crecer.py
"""
import numpy as np

from crecer import crecer, ensanchar
from gpt import GPT, AdamW, entrenar
from tensor import a_cpu

azar = np.random.default_rng(0)
VOCAB = 50
texto = np.tile(azar.integers(0, VOCAB, size=40), 30)   # algo que aprender

# Un Jarvis chiquito que ya aprendió algo
chico = GPT(vocabulario=VOCAB, contexto=16, d=32, capas=2, cabezas=2)
entrenar(chico, texto, pasos=150, lote=8, tasa=3e-3, avisar=None)
x = np.stack([texto[i:i + 16] for i in (0, 7, 50)])
y = np.stack([texto[i + 1:i + 17] for i in (0, 7, 50)])
antes = a_cpu(chico(x).datos)
error_antes = float(a_cpu(chico.perdida(x, y).datos))

# 1. Debe contestar EXACTAMENTE igual (con reparto parejo y al azar)
for veces, mezcla in ((2, 0), (3, 0), (3, 0.5)):
    ancho = ensanchar(chico, veces, mezcla=mezcla)
    assert ancho.config["d"] == 32 * veces
    assert ancho.config["cabezas"] == 2 * veces
    diferencia = np.abs(a_cpu(ancho(x).datos) - antes).max()
    assert diferencia < 1e-4, diferencia
    print(f"  ✅ ×{veces} de ancho (reparto {mezcla}): contesta igual "
          f"(diferencia {diferencia:.1e})")

# 2. El error es el mismo
ancho = ensanchar(chico, 3)
error_ancho = float(a_cpu(ancho.perdida(x, y).datos))
assert abs(error_ancho - error_antes) < 1e-3, (error_antes, error_ancho)
print(f"  ✅ no olvida nada: error {error_antes:.4f} -> {error_ancho:.4f}")

# 3. Todo junto: ancho + capas + contexto, sigue sabiendo lo mismo
grande = crecer(chico, capas_nuevas=2, contexto_nuevo=32, ancho_nuevo=96)
c = grande.config
assert (c["d"], c["capas"], c["contexto"], c["cabezas"]) == (96, 4, 32, 6)
error_grande = float(a_cpu(grande.perdida(x, y).datos))
assert abs(error_grande - error_antes) < 1e-3, (error_antes, error_grande)
print(f"  ✅ ancho 32->96, capas 2->4, contexto 16->32: "
      f"{chico.cuantos_parametros():,} -> {grande.cuantos_parametros():,} "
      f"parámetros, error {error_grande:.4f}")

# 4. Las copias se separan al aprender (si no, crecer no serviría).
# Se mide con las copias del vocabulario: nacen idénticas.
d = 32
nuevo_texto = np.random.default_rng(5).integers(0, VOCAB, size=1200)
w = a_cpu(ancho.tokens.datos)
assert np.abs(w[:, :d] - w[:, d:2 * d]).max() == 0
entrenar(ancho, nuevo_texto, pasos=60, lote=8, tasa=1e-3, avisar=None)
w = a_cpu(ancho.tokens.datos)
separacion = np.abs(w[:, :d] - w[:, d:2 * d]).mean() / np.abs(w).mean()
assert separacion > 0.05, separacion
print(f"  ✅ las copias se vuelven distintas al aprender "
      f"(0 -> {separacion:.0%} de diferencia)")

# 5. Ya grande, sigue aprendiendo (texto nuevo)
xn = np.stack([nuevo_texto[i:i + 16] for i in (0, 100, 500)])
yn = np.stack([nuevo_texto[i + 1:i + 17] for i in (0, 100, 500)])
grande2 = ensanchar(chico, 3)
error_ini = float(a_cpu(grande2.perdida(xn, yn).datos))
entrenar(grande2, nuevo_texto, pasos=100, lote=8, tasa=1e-3, avisar=None)
error_fin = float(a_cpu(grande2.perdida(xn, yn).datos))
assert error_fin < error_ini
print(f"  ✅ sigue aprendiendo después de crecer: {error_ini:.3f} -> "
      f"{error_fin:.3f}")

# 6. Lotes acumulados: lote 4 × 4 da las mismas derivadas que lote 16
a = GPT(vocabulario=VOCAB, contexto=16, d=32, capas=1, cabezas=2)
b = GPT(vocabulario=VOCAB, contexto=16, d=32, capas=1, cabezas=2)
inicios = np.arange(16) * 3
X = np.stack([texto[i:i + 16] for i in inicios])
Y = np.stack([texto[i + 1:i + 17] for i in inicios])
a.perdida(X, Y).backward()
for k in range(4):
    (b.perdida(X[k * 4:(k + 1) * 4], Y[k * 4:(k + 1) * 4]) * 0.25).backward()
peor = max(np.abs(a_cpu(p.grad) - a_cpu(q.grad)).max()
           for p, q in zip(a.parametros(), b.parametros()))
assert peor < 1e-5, peor
print(f"  ✅ 4 lotes de 4 acumulados = 1 lote de 16 (diferencia {peor:.1e})")

historial = entrenar(GPT(vocabulario=VOCAB, contexto=16, d=32, capas=1,
                         cabezas=2), texto, pasos=40, lote=4, acumular=4,
                     tasa=3e-3, avisar=None,
                     optim=None)
assert historial[-1] < historial[0]
print(f"  ✅ entrenar(acumular=4) aprende: {historial[0]:.3f} -> "
      f"{historial[-1]:.3f}")

print("\n🌱 Mileen 1.6 lista: Jarvis ya puede crecer a lo ancho sin olvidar")
