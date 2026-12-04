"""Enseña a platicar con PyTorch y guarda en el formato de Mileen.

    JARVIS_CARPETA=/opt/jarvis/cerebro python jarvis_pt/ajustar.py
"""
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# El código compartido para preparar los datos usa NumPy.
os.environ["MILEEN_GPU"] = "0"

import numpy as np
import torch

from ajustar_jarvis import ajustar
from jarvis_pt.entrenar import DISPOSITIVO, GPU, contexto_mixto, crear_optimizador
from jarvis_pt.modelo import JarvisGPT


def entrenar_ronda(modelo, tokens, *, pasos, lote, tasa, avisar_cada, semilla,
                   optim, pesos):
    t = modelo.config["contexto"]
    if len(tokens) <= t + 1:
        raise ValueError("Hace falta más texto que el tamaño del contexto.")
    tokens = np.asarray(tokens, dtype=np.int64)
    pesos = np.asarray(pesos, dtype=np.float32)
    azar = np.random.default_rng(semilla)
    offsets = np.arange(t + 1)
    errores = []
    modelo.train()
    for paso in range(1, pasos + 1):
        inicios = azar.integers(0, len(tokens) - t - 1, size=lote)
        indices = inicios[:, None] + offsets
        ids = torch.from_numpy(tokens[indices]).to(DISPOSITIVO)
        # El peso corresponde al token que se predice, uno después de la entrada.
        w = torch.from_numpy(pesos[indices[:, 1:]]).to(DISPOSITIVO)
        optim.zero_grad(set_to_none=True)
        with contexto_mixto():
            _, perdida = modelo(ids[:, :-1], ids[:, 1:], w)
        perdida.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        optim.step()
        errores.append(perdida.detach())
        if paso == 1 or paso % avisar_cada == 0:
            error = float(torch.stack(errores[-avisar_cada:]).mean())
            print(f"paso {paso}/{pasos} · error {error:.3f}", flush=True)

    if not all(torch.isfinite(p).all() for p in modelo.parameters()):
        raise SystemExit("El ajuste produjo números inválidos. Se conserva el último guardado.")


def main():
    pasos = int(os.environ.get("JARVIS_PASOS_PLATICA", 1500 if GPU else 150))
    lote = int(os.environ.get("JARVIS_LOTE", 8 if GPU else 4))
    print("Calculadora: PyTorch · " + ("GPU (bf16)" if GPU else "CPU (fp32)"))
    ajustar(lambda ruta: JarvisGPT.desde_npz(ruta).to(DISPOSITIVO),
            JarvisGPT.guardar_npz, crear_optimizador, entrenar_ronda, pasos, lote)


if __name__ == "__main__":
    main()
