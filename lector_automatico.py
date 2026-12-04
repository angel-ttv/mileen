"""Mileen 2.1: el lector automático de Jarvis.

Para que Jarvis nunca se quede sin qué leer: revisa cuántas veces ya releyó
su texto y, cuando ya lo leyó LECTURAS veces, baja una parte NUEVA de
internet en español (FineWeb-2, con bajar_web.py) y guarda la vieja en
jarvis/leidos/. Así siempre está leyendo algo distinto, sin que la memoria
de la máquina crezca sin control.

Lo corre solo la máquina de la nube antes de cada vuelta de entrenamiento:
    python lector_automatico.py
También lo puedes correr tú en Colab (con JARVIS_CARPETA puesto).

Ajustes (variables de entorno):
    JARVIS_LECTURAS=2     cuántas veces releer antes de cambiar de texto
    JARVIS_MB_NUEVOS=500  cuántos MB de texto nuevo bajar cada vez
    JARVIS_LOTE / JARVIS_ACUMULAR: los mismos del entrenamiento
"""
import glob
import json
import os

import numpy as np

CARPETA = os.environ.get("JARVIS_CARPETA", "jarvis")
LECTURAS = float(os.environ.get("JARVIS_LECTURAS", 2))
MB_NUEVOS = float(os.environ.get("JARVIS_MB_NUEVOS", 500))
LOTE_TOTAL = (int(os.environ.get("JARVIS_LOTE", 32))
              * int(os.environ.get("JARVIS_ACUMULAR", 1)))


def leer_json(ruta, defecto):
    try:
        with open(ruta) as f:
            return json.load(f)
    except (OSError, ValueError):
        return defecto


def main():
    ruta_modelo = os.path.join(CARPETA, "jarvis_v0.npz")
    if not os.path.exists(ruta_modelo):
        print("📚 Lector: todavía no hay Jarvis, no reviso nada.")
        return
    contexto = json.loads(str(np.load(ruta_modelo)["config"]))["contexto"]
    pasos = leer_json(os.path.join(CARPETA, "progreso.json"),
                      {}).get("pasos_hechos", 0)

    tokens = glob.glob(os.path.join(CARPETA, "tokens_*.npy"))
    if not tokens:
        print("📚 Lector: los tokens se calcularán al entrenar; reviso luego.")
        return
    total = len(np.load(tokens[0], mmap_mode="r"))

    ruta_lector = os.path.join(CARPETA, "lector.json")
    lector = leer_json(ruta_lector, None)
    if lector is None:
        # Primera vez: empieza a contar desde ahora.
        lector = {"pasos_al_cambiar": pasos, "cambios": 0}
        with open(ruta_lector, "w") as f:
            json.dump(lector, f)

    leidos = (pasos - lector["pasos_al_cambiar"]) * LOTE_TOTAL * contexto
    veces = leidos / max(total, 1)
    print(f"📚 Lector: {total:,} tokens de texto · ya los leyó "
          f"{veces:.2f} veces (cambio a las {LECTURAS:g})")
    if veces < LECTURAS:
        return

    print(f"🌐 Ya los releyó {veces:.1f} veces: bajo {MB_NUEVOS:g} MB nuevos")
    from bajar_web import leer_parte
    nueva = leer_parte(CARPETA, MB_NUEVOS, solo_nueva=True)
    if nueva is None:
        print("🎉 Se acabó el texto web de la fuente: sigue releyendo")
    lector = {"pasos_al_cambiar": pasos, "cambios": lector["cambios"] + 1}
    with open(ruta_lector, "w") as f:
        json.dump(lector, f)


if __name__ == "__main__":
    main()
