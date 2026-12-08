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
    JARVIS_LECTURAS=1     cuántas veces leer antes de cambiar de texto
    JARVIS_MB_NUEVOS=2000 cuántos MB de texto web nuevo bajar cada vez
    JARVIS_MB_WIKI=300    cuántos MB de Wikipedia nueva bajar cada vez
    JARVIS_GB_MAX=200     cuántos GB de texto nuevo bajar en total
    JARVIS_LOTE / JARVIS_ACUMULAR: los mismos del entrenamiento
"""
import glob
import json
import os

import numpy as np

CARPETA = os.environ.get("JARVIS_CARPETA", "jarvis")
LECTURAS = float(os.environ.get("JARVIS_LECTURAS", 1))
MB_NUEVOS = float(os.environ.get("JARVIS_MB_NUEVOS", 2000))
MB_WIKI = float(os.environ.get("JARVIS_MB_WIKI", 300))
# Inglés (0 = nada). Para el Jarvis bilingüe: ~30% del texto nuevo.
MB_INGLES = float(os.environ.get("JARVIS_MB_INGLES", 0))
GB_MAX = float(os.environ.get("JARVIS_GB_MAX", 200))
LOTE_TOTAL = (int(os.environ.get("JARVIS_LOTE", 32))
              * int(os.environ.get("JARVIS_ACUMULAR", 1)))


def leer_json(ruta, defecto):
    try:
        with open(ruta) as f:
            return json.load(f)
    except (OSError, ValueError):
        return defecto


def leer_ya():
    """¿Pidieron texto nuevo YA? Aviso gs://CUBETA/jarvis/LEER_YA (se borra
    al usarlo). Se revisa aquí (y no en inicio.sh) porque este archivo se
    vuelve a leer en cada vuelta, sin reiniciar la máquina."""
    import subprocess
    import urllib.request
    try:
        pedido = urllib.request.Request(
            "http://metadata.google.internal/computeMetadata/v1/instance/attributes/cubeta",
            headers={"Metadata-Flavor": "Google"})
        cubeta = urllib.request.urlopen(pedido, timeout=3).read().decode().strip()
        r = subprocess.run(["gcloud", "storage", "rm", f"gs://{cubeta}/jarvis/LEER_YA"],
                           capture_output=True, timeout=60)
    except Exception:                       # fuera de la nube: no hay aviso
        return False
    if r.returncode == 0:
        print("📚 Me pediste texto nuevo ya: no espero a terminar de releer")
        return True
    return False


def main():
    ruta_modelo = os.path.join(CARPETA, "jarvis_v0.npz")
    if not os.path.exists(ruta_modelo):
        print("📚 Lector: todavía no hay Jarvis, no reviso nada.")
        return
    contexto = json.loads(str(np.load(ruta_modelo)["config"]))["contexto"]
    pasos = leer_json(os.path.join(CARPETA, "progreso.json"),
                      {}).get("pasos_hechos", 0)

    total = leer_json(os.path.join(CARPETA, "tokens_actuales.json"),
                      {}).get("total")
    if not total:
        print("📚 Lector: los tokens se calcularán al entrenar; reviso luego.")
        return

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
    if veces < LECTURAS and not leer_ya():
        return

    bajados = lector.get("mb_bajados", 0)
    if bajados >= GB_MAX * 1000:
        print(f"🏁 Ya bajó {bajados / 1000:.0f} GB (la meta era {GB_MAX:g} GB): "
              "sigue releyendo lo que tiene")
        return

    print(f"🌐 Ya lo leyó {veces:.1f} veces: bajo {MB_NUEVOS:g} MB de web y "
          f"{MB_WIKI:g} MB de Wikipedia nuevos "
          f"(lleva {bajados / 1000:.1f} de {GB_MAX:g} GB)")
    from bajar_web import leer_parte
    nueva = leer_parte(CARPETA, MB_NUEVOS, solo_nueva=True)
    if nueva is None:
        print("🎉 Se acabó el texto web de la fuente: sigue releyendo")
    else:
        bajados += os.path.getsize(nueva) / 1e6
    if MB_INGLES > 0:
        try:
            ingles = leer_parte(CARPETA, MB_INGLES, solo_nueva=True, idioma="en")
            if ingles is not None:
                bajados += os.path.getsize(ingles) / 1e6
        except Exception as error:  # noqa: BLE001 - el español sigue igual
            print(f"   (Inglés no se pudo esta vez: {str(error)[:150]})")
    try:
        import wikipedia
        wiki = wikipedia.leer_parte(CARPETA, MB_WIKI, solo_nueva=True)
        if wiki is not None:
            bajados += os.path.getsize(wiki) / 1e6
    except Exception as error:  # noqa: BLE001 - la web sola también sirve
        print(f"   (Wikipedia no se pudo esta vez: {str(error)[:150]})")
    # Lo ya leído se borra de la máquina: está en internet si se ocupa otra
    # vez, y 200 GB no caben en el disco.
    for vieja in glob.glob(os.path.join(CARPETA, "leidos", "*.txt")):
        os.remove(vieja)
    lector = {"pasos_al_cambiar": pasos, "cambios": lector["cambios"] + 1,
              "mb_bajados": bajados}
    with open(ruta_lector, "w") as f:
        json.dump(lector, f)


if __name__ == "__main__":
    main()
