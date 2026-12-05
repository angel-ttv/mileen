"""Grafica los checkpoints del log de Jarvis desde una terminal.

Uso: python monitorear_jarvis.py entrenamiento.log --cada 30
Con --cada 0 se genera la imagen una sola vez.
"""
import argparse
from pathlib import Path
import re
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CHECKPOINT = re.compile(
    r"^---\s+([\d,]+) pasos en total\b.*?"
    r"([\d,]+) tokens/s\s*·.*?error de prueba\s+([\d.]+)\s*·.*?guardado"
)


def leer_checkpoints(log):
    """De cada paso conserva el último checkpoint guardado en el log."""
    puntos = {}
    with log.open(encoding="utf-8", errors="replace") as archivo:
        for linea in archivo:
            coincidencia = CHECKPOINT.search(linea)
            if coincidencia:
                paso, velocidad, perdida = coincidencia.groups()
                puntos[int(paso.replace(",", ""))] = (
                    int(velocidad.replace(",", "")),
                    float(perdida),
                )
    return sorted(puntos.items())


def graficar(puntos, salida):
    pasos = [paso for paso, _ in puntos]
    fig, (error, ritmo) = plt.subplots(
        2, 1, sharex=True, figsize=(9, 6), layout="constrained"
    )
    fig.suptitle("Jarvis · Entrenamiento")
    error.plot(pasos, [dato[1] for _, dato in puntos], "o-", color="#228356")
    error.set_ylabel("Error de prueba")
    ritmo.plot(pasos, [dato[0] for _, dato in puntos], "o-", color="#376bc0")
    ritmo.set_ylabel("Tokens por segundo")
    ritmo.set_xlabel("Pasos acumulados")
    ritmo.ticklabel_format(axis="x", style="plain", useOffset=False)
    for eje in (error, ritmo):
        eje.grid(alpha=0.22)

    temporal = salida.with_suffix(".tmp.png")
    try:
        fig.savefig(temporal, dpi=160)
        temporal.replace(salida)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--salida", type=Path, default=Path("jarvis_progreso.png"))
    parser.add_argument(
        "--cada", type=float, default=0,
        help="segundos entre actualizaciones (0 para una sola)",
    )
    args = parser.parse_args()

    if args.cada < 0 or args.salida.suffix.lower() != ".png":
        parser.error("usa un intervalo no negativo y una salida .png")

    rutas_imagen = {
        args.salida.resolve(),
        args.salida.with_suffix(".tmp.png").resolve(),
    }
    if args.log.resolve() in rutas_imagen:
        parser.error("el log debe ser distinto de los archivos de imagen")

    anteriores = []
    try:
        while True:
            try:
                puntos = leer_checkpoints(args.log)
            except FileNotFoundError:
                puntos = []
            if puntos and puntos != anteriores:
                graficar(puntos, args.salida)
                anteriores = puntos
                print(f"{len(puntos)} checkpoints · {args.salida}", flush=True)
            if not args.cada:
                if not puntos:
                    parser.exit(1, "Todavía no hay checkpoints guardados en ese log.\n")
                break
            time.sleep(args.cada)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
