"""Mileen 1.1: Jarvis lee la Wikipedia en español POR PARTES.

Cada vez que lo corres baja la SIGUIENTE parte (no empieza desde el
principio) y la guarda en jarvis/libros/wikipedia_es_0001.txt, _0002...
Así, sesión por sesión, Jarvis va leyendo toda la Wikipedia.

Uso en Colab (después de montar tu Drive y poner JARVIS_CARPETA):
    !pip install -q datasets
    !python wikipedia.py --mb 400 --solo-nueva

Notas:
  - Solo usa la librería `datasets` para BAJAR el texto. No trae ningún
    modelo ni nada aprendido: el cerebro sigue siendo 100% de Mileen.
  - Si Colab se corta a la mitad, la parte incompleta se borra y la próxima
    vez se baja otra vez completa.
  - Para que Jarvis lea solo la parte nueva (y no repita las viejas), usa
    --solo-nueva: mueve las partes anteriores a jarvis/leidos/.
  - Si ya tenías un wikipedia_es.txt bajado con la celda vieja, lo detecta
    y sigue después de esos artículos (no los vuelve a bajar).
  - Tamaño recomendado por sesión: 400 MB. Con 8,000 pasos Jarvis lee cada
    artículo como 2 veces. Más grande no conviene: convertir a tokens usa
    mucha RAM de Colab.
"""
import argparse
import glob
import json
import os
import re
import shutil

BASURA = ["Referencias", "Véase también", "Enlaces externos",
          "Bibliografía", "Notas", "Fuentes", "Lecturas adicionales"]
PATRON = re.compile(r"\n(" + "|".join(BASURA) + r")\s*\n")
MIN_LETRAS = 500   # artículos más cortos casi no traen nada útil


def limpiar(texto):
    """Corta referencias y enlaces, y quita espacios de más."""
    m = PATRON.search(texto)
    if m:
        texto = texto[:m.start()]
    texto = re.sub(r"[ \t]+", " ", texto)
    return re.sub(r"\n{3,}", "\n\n", texto).strip()


def articulos_ya_leidos(ds, carpeta):
    """Para un wikipedia_es.txt que se bajó antes de existir este archivo
    (sin wikipedia_progreso.json): cuenta cuántos artículos trae, recorriendo
    la Wikipedia en el mismo orden hasta juntar los mismos MB. Así la
    siguiente parte empieza justo donde se quedó y no se repite nada."""
    viejos = [r for r in glob.glob(os.path.join(carpeta, "*", "wikipedia_es.txt"))]
    if not viejos:
        return 0
    meta = sum(os.path.getsize(r) for r in viejos)
    print(f"🔎 Encontré {meta / 1e6:.0f} MB de Wikipedia bajados antes. "
          "Contando hasta dónde llegaste (unos minutos)...")
    vistos, total = 0, 0
    for art in ds:
        vistos += 1
        texto = limpiar(art["text"])
        if len(texto) < MIN_LETRAS:
            continue
        total += len((art["title"] + "\n\n" + texto + "\n\n").encode("utf-8"))
        if total >= meta:
            break
    print(f"   Ya habías leído hasta el artículo {vistos:,}")
    return vistos


def leer_parte(carpeta, mb, solo_nueva=False):
    libros = os.path.join(carpeta, "libros")
    os.makedirs(libros, exist_ok=True)
    ruta_prog = os.path.join(carpeta, "wikipedia_progreso.json")
    prog = {"vistos": 0, "parte": 0}
    if os.path.exists(ruta_prog):
        prog = json.load(open(ruta_prog))
    else:
        from datasets import load_dataset
        prog["vistos"] = articulos_ya_leidos(
            load_dataset("wikimedia/wikipedia", "20231101.es",
                         split="train", streaming=True), carpeta)

    if solo_nueva:
        leidos = os.path.join(carpeta, "leidos")
        os.makedirs(leidos, exist_ok=True)
        for vieja in glob.glob(os.path.join(libros, "wikipedia_es*.txt")):
            if os.path.exists(os.path.join(leidos, os.path.basename(vieja))):
                os.remove(os.path.join(leidos, os.path.basename(vieja)))
            shutil.move(vieja, os.path.join(leidos, os.path.basename(vieja)))

    from datasets import load_dataset   # solo para bajar el texto
    ds = load_dataset("wikimedia/wikipedia", "20231101.es",
                      split="train", streaming=True)
    if prog["vistos"]:
        ds = ds.skip(prog["vistos"])     # saltar lo que ya leyó

    parte = prog["parte"] + 1
    ruta = os.path.join(libros, f"wikipedia_es_{parte:04d}.txt")
    temporal = ruta + ".tmp"
    vistos, guardados, total = prog["vistos"], 0, 0
    print(f"📖 Parte {parte}: empieza en el artículo {vistos:,}")
    with open(temporal, "w", encoding="utf-8") as f:
        for art in ds:
            vistos += 1
            texto = limpiar(art["text"])
            if len(texto) < MIN_LETRAS:
                continue
            doc = art["title"] + "\n\n" + texto + "\n\n"
            f.write(doc)
            total += len(doc.encode("utf-8"))
            guardados += 1
            if guardados % 5000 == 0:
                print(f"   {guardados:,} artículos · {total / 1e6:.0f} MB")
            if total >= mb * 1e6:
                break
    if guardados == 0:
        os.remove(temporal)
        print("🎉 Ya no hay más: Jarvis leyó toda la Wikipedia")
        return None
    os.replace(temporal, ruta)           # ya completa: ahora sí cuenta
    with open(ruta_prog, "w") as f:
        json.dump({"vistos": vistos, "parte": parte}, f)
    print(f"✅ {guardados:,} artículos ({total / 1e6:.0f} MB) en {ruta}")
    print(f"   Llevas {vistos:,} artículos de unos 1.9 millones")
    return ruta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Bajar la siguiente parte de "
                                "la Wikipedia para Jarvis")
    p.add_argument("--mb", type=float, default=200,
                   help="cuántos MB bajar en esta parte")
    p.add_argument("--solo-nueva", action="store_true",
                   help="mover las partes ya leídas a jarvis/leidos/")
    a = p.parse_args()
    leer_parte(os.environ.get("JARVIS_CARPETA", "jarvis"), a.mb, a.solo_nueva)
