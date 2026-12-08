"""Mileen 1.5: Jarvis lee texto de internet en español (además de Wikipedia).

Wikipedia le enseña a escribir como enciclopedia. Para que hable más normal
necesita leer de todo: blogs, noticias, foros, recetas, tutoriales...

De dónde sale:
  - FineWeb2-HQ (español): páginas web ya limpias y filtradas por calidad.
  - Si esa no se puede, usa FineWeb-2 (español), más grande pero menos fina.
  Las dos son públicas (licencia ODC-By) y ya vienen sin basura ni repetidos.

Igual que wikipedia.py, baja POR PARTES:
  jarvis/libros/web_es_0001.txt, _0002...  y recuerda hasta dónde llegó
  en jarvis/web_progreso.json para no repetir.

Uso en Colab (después de montar tu Drive y poner JARVIS_CARPETA):
    !pip install -q datasets
    !python bajar_web.py --mb 1500

Notas:
  - Solo usa `datasets` para BAJAR texto. Ningún modelo pre-entrenado.
  - Quita las páginas con muchas letras que Jarvis no conoce (emojis, chino,
    árabe...): esas se volverían puros <?> y le enseñarían basura.
  - 1500 MB necesitan RAM de sobra al convertir a tokens: usa la A100 o
    activa "Alta capacidad de RAM".
"""
import argparse
import glob
import json
import os
import re
import shutil

FUENTES = [
    ("epfml/FineWeb2-HQ", "spa_Latn"),
    ("HuggingFaceFW/fineweb-2", "spa_Latn"),
]
# Inglés (para el Jarvis bilingüe de 1 B): el 10% de mejor calidad de FineWeb.
FUENTES_EN = [
    ("epfml/FineWeb-HQ", None),
    ("HuggingFaceFW/fineweb-edu", "sample-10BT"),
]
MIN_LETRAS = 400          # páginas más cortas casi no traen nada útil
MAX_DESCONOCIDAS = 0.002  # si más del 0.2% son letras raras, se tira


def letras_conocidas(carpeta):
    """Las letras que el tokenizador de Jarvis ya conoce."""
    ruta = os.path.join(carpeta, "tokenizador.json")
    if not os.path.exists(ruta):
        return None
    vocab = json.load(open(ruta, encoding="utf-8"))["vocabulario"]
    return {p for p in vocab if len(p) == 1}


def patron_raras(conocidas):
    """Expresión que encuentra las letras que Jarvis NO conoce (rápido)."""
    if not conocidas:
        return None
    return re.compile("[^" + "".join(re.escape(c) for c in sorted(conocidas))
                      + "]")


def limpiar(texto, conocidas):
    """Regresa el texto limpio, o None si no sirve.
    `conocidas` es el patrón de patron_raras() (o un set, como antes)."""
    texto = re.sub(r"[ \t]+", " ", texto)
    texto = re.sub(r"\n{3,}", "\n\n", texto).strip()
    if len(texto) < MIN_LETRAS:
        return None
    if isinstance(conocidas, (set, frozenset)):
        conocidas = patron_raras(conocidas)
    if conocidas is not None:
        raras = len(conocidas.findall(texto))
        if raras > len(texto) * MAX_DESCONOCIDAS:
            return None
        if raras:
            texto = conocidas.sub("", texto)
    return texto


def abrir(fuente):
    from datasets import load_dataset   # solo para bajar el texto
    nombre, config = fuente
    if config is None:
        return load_dataset(nombre, split="train", streaming=True)
    return load_dataset(nombre, config, split="train", streaming=True)


def leer_parte(carpeta, mb, solo_nueva=False, idioma="es"):
    """idioma "es" (FineWeb2-HQ en español) o "en" (FineWeb-HQ en inglés).
    Cada idioma lleva su propia cuenta y sus propios archivos."""
    libros = os.path.join(carpeta, "libros")
    os.makedirs(libros, exist_ok=True)
    pre = "web_es" if idioma == "es" else "web_en"
    ruta_prog = os.path.join(carpeta, "web_progreso.json" if idioma == "es"
                             else "web_en_progreso.json")
    prog = {"vistos": 0, "parte": 0, "fuente": None}
    if os.path.exists(ruta_prog):
        prog = json.load(open(ruta_prog))

    if solo_nueva:
        leidos = os.path.join(carpeta, "leidos")
        os.makedirs(leidos, exist_ok=True)
        for vieja in glob.glob(os.path.join(libros, f"{pre}*.txt")):
            destino = os.path.join(leidos, os.path.basename(vieja))
            if os.path.exists(destino):
                os.remove(destino)
            shutil.move(vieja, destino)

    # Usar la misma fuente que la vez pasada (si no, el conteo no cuadra).
    todas = FUENTES if idioma == "es" else FUENTES_EN
    fuentes = [tuple(prog["fuente"])] if prog.get("fuente") else todas
    ds, fuente = None, None
    for f in fuentes:
        try:
            ds, fuente = abrir(f), f
            break
        except Exception as error:  # noqa: BLE001
            print(f"   No se pudo abrir {f[0]}: {error}")
    if ds is None:
        raise SystemExit("No se pudo abrir ninguna fuente de texto web.")
    print(f"🌐 Fuente: {fuente[0]} ({fuente[1]})")
    if prog["vistos"]:
        ds = ds.skip(prog["vistos"])     # saltar lo que ya leyó

    conocidas = patron_raras(letras_conocidas(carpeta))
    if conocidas is None:
        print("⚠️  No hay tokenizador todavía: no filtro letras raras")

    parte = prog["parte"] + 1
    ruta = os.path.join(libros, f"{pre}_{parte:04d}.txt")
    temporal = ruta + ".tmp"
    vistos, guardados, tirados, total = prog["vistos"], 0, 0, 0
    print(f"📖 Parte {parte}: empieza en la página {vistos:,}")
    with open(temporal, "w", encoding="utf-8") as f:
        for pagina in ds:
            vistos += 1
            texto = limpiar(pagina["text"], conocidas)
            if texto is None:
                tirados += 1
                continue
            doc = texto + "\n\n"
            f.write(doc)
            total += len(doc.encode("utf-8"))
            guardados += 1
            if guardados % 20000 == 0:
                print(f"   {guardados:,} páginas · {total / 1e6:.0f} MB "
                      f"· {tirados:,} tiradas", flush=True)
            if total >= mb * 1e6:
                break
    if guardados == 0:
        os.remove(temporal)
        print("🎉 Ya no hay más páginas en esta fuente")
        return None
    os.replace(temporal, ruta)           # ya completa: ahora sí cuenta
    with open(ruta_prog, "w") as f:
        json.dump({"vistos": vistos, "parte": parte,
                   "fuente": list(fuente)}, f)
    print(f"✅ {guardados:,} páginas ({total / 1e6:.0f} MB) en {ruta}")
    print(f"   Tiradas por cortas o con letras raras: {tirados:,}")
    return ruta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Bajar la siguiente parte de "
                                "texto web en español para Jarvis")
    p.add_argument("--mb", type=float, default=1000,
                   help="cuántos MB bajar en esta parte")
    p.add_argument("--solo-nueva", action="store_true",
                   help="mover las partes web ya leídas a jarvis/leidos/")
    p.add_argument("--idioma", default="es", choices=["es", "en"])
    a = p.parse_args()
    leer_parte(os.environ.get("JARVIS_CARPETA", "jarvis"), a.mb, a.solo_nueva,
               a.idioma)
