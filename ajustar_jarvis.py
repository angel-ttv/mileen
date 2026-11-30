"""Ajuste fino: le enseña a Jarvis a PLATICAR.

Jarvis v0 ya sabe escribir español (leyó el Quijote). Aquí aprende el
formato de una plática: después de "Tú: ..." viene "Jarvis: ..." con una
respuesta, y luego se calla.

En Colab (después de entrenar_jarvis.py):
    from google.colab import drive; drive.mount('/content/drive')
    %env JARVIS_CARPETA=/content/drive/MyDrive/jarvis
    !python ajustar_jarvis.py

Tus pláticas van en  jarvis/platicas/*.txt  así:

    Tú: hola
    Jarvis: ¡Qué onda, Ángel! ¿En qué te ayudo?
    Tú: nada, solo saludando
    Jarvis: Va, aquí ando.

(Una línea en blanco separa una plática de otra.)

Qué hace:
  - Carga a Jarvis v0 (no lo borra: el que platica se guarda aparte, en
    jarvis_platica.npz). Si ya hay uno que platica, sigue desde ahí.
  - Mezcla tus pláticas con un poco del libro, para que no olvide el
    español mientras aprende a contestar.
  - Usa una tasa más chiquita: ya sabe mucho, solo hay que "acomodarlo".
"""
import glob
import json
import os
import time

import numpy as np

from gpt import GPT, AdamW, entrenar
from tensor import EN_GPU
from tokenizador import Tokenizador

CARPETA = os.environ.get("JARVIS_CARPETA", "jarvis")
CARPETA_PLATICAS = os.path.join(CARPETA, "platicas")
PASOS = 1500 if EN_GPU else 150
LOTE = 32 if EN_GPU else 8
TASA = 1e-4              # más chiquita que al leer (3e-4)
PARTE_LIBRO = 0.3        # 30% libro, 70% pláticas
PRUEBAS = ["hola", "¿quién eres?", "¿qué sabes hacer?"]


def leer_platicas():
    archivos = sorted(glob.glob(os.path.join(CARPETA_PLATICAS, "*.txt")))
    texto = "\n\n".join(open(r, encoding="utf-8").read().strip()
                        for r in archivos)
    platicas = [p.strip() for p in texto.split("\n\n") if "Jarvis:" in p]
    print(f"Pláticas: {len(platicas)} en {len(archivos)} archivo(s) de "
          f"{CARPETA_PLATICAS}/")
    if len(platicas) < 10:
        raise SystemExit("Escribe al menos 10 pláticas en "
                         f"{CARPETA_PLATICAS}/ (mira el ejemplo).")
    return platicas


def leer_libro():
    partes = []
    for ruta in sorted(glob.glob(os.path.join(CARPETA, "libros", "*.txt"))):
        t = open(ruta, encoding="utf-8").read()
        i, f = t.find("*** START OF"), t.find("*** END OF")
        if i != -1 and f != -1:
            t = t[t.find("\n", i) + 1:f]
        partes.append(t.replace("\r\n", "\n"))
    return "\n\n".join(partes)


def responder(modelo, tok, historia, temperatura=0.7):
    """Le da la plática hasta ahora + 'Jarvis:' y deja que conteste
    hasta el primer salto de línea (ahí termina su turno)."""
    saltos = {i for i, p in enumerate(tok.vocabulario) if "\n" in p}
    inicio = tok.codificar(historia + "\nJarvis:")
    ids = modelo.generar(inicio, cuantos=60, temperatura=temperatura,
                         parar_en=saltos)
    return tok.decodificar(ids[len(inicio):]).strip()


def main():
    print("Calculadora:", "GPU (CuPy) 🚀" if EN_GPU else "CPU (NumPy)")
    tok = Tokenizador.cargar(os.path.join(CARPETA, "tokenizador.json"))
    ruta_base = os.path.join(CARPETA, "jarvis_v0.npz")
    ruta = os.path.join(CARPETA, "jarvis_platica.npz")
    ruta_progreso = os.path.join(CARPETA, "progreso_platica.json")

    hechos_antes = 0
    if os.path.exists(ruta):
        modelo = GPT.cargar(ruta)
        if os.path.exists(ruta_progreso):
            hechos_antes = json.load(open(ruta_progreso))["pasos_hechos"]
        print(f"🗣️ Jarvis platicador encontrado: sigue desde el paso "
              f"{hechos_antes:,}")
    else:
        modelo = GPT.cargar(ruta_base)
        print("📖→🗣️ Partiendo de Jarvis v0 (el que sabe leer)")

    platicas = leer_platicas()
    libro = tok.codificar(leer_libro())
    t_platicas = tok.codificar("\n\n".join(platicas) + "\n\n")
    # Repetir las pláticas hasta que sean ~70% de lo que ve.
    veces = max(1, round(len(libro) * (1 - PARTE_LIBRO) / PARTE_LIBRO
                         / max(len(t_platicas), 1)))
    tokens = libro + t_platicas * veces
    print(f"Mezcla: {len(libro):,} tokens de libro + pláticas ×{veces}\n")

    optim = AdamW(modelo.parametros(), tasa=TASA)
    bloque = max(PASOS // 3, 1)
    t0 = time.time()
    for ronda in range(PASOS // bloque):
        entrenar(modelo, tokens, pasos=bloque, lote=LOTE, tasa=TASA,
                 avisar_cada=max(bloque // 2, 1),
                 semilla=10_000 + hechos_antes + ronda, optim=optim)
        hechos = hechos_antes + (ronda + 1) * bloque
        temporal = ruta.replace(".npz", ".tmp.npz")
        modelo.guardar(temporal)
        os.replace(temporal, ruta)
        with open(ruta_progreso, "w") as f:
            json.dump({"pasos_hechos": hechos}, f)
        print(f"--- {hechos:,} pasos · {time.time() - t0:.0f} s · "
              "💾 guardado · así contesta ahora:")
        for pregunta in PRUEBAS:
            print(f"   Tú: {pregunta}\n   Jarvis: "
                  f"{responder(modelo, tok, 'Tú: ' + pregunta)}")
        print()

    print("✅ Listo. Para platicar:  !python hablar_jarvis.py")


if __name__ == "__main__":
    main()