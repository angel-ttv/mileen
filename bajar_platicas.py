"""Baja MILES de pláticas de ejemplo en español para enseñarle a Jarvis a
contestar (en vez de escribir como Wikipedia).

Fuente: bertin-project/alpaca-spanish (Hugging Face, licencia CC BY 4.0):
~52 mil pares de "pregunta → respuesta" traducidos al español.

Las guarda en  jarvis/platicas/alpaca_es_v2.txt  (más las casuales de
platicas_casuales.py en casuales.txt) con el formato de siempre:

    Tú: ¿Qué significa DNA?
    Jarvis: DNA significa ácido desoxirribonucleico.

Solo se queda con respuestas cortas y de una línea (Jarvis termina su turno
en el salto de línea y contesta máximo ~60 piezas).

    %env JARVIS_CARPETA=/content/drive/MyDrive/jarvis
    !python bajar_platicas.py
"""
import os
import random
import re

from platicas_casuales import platicas as platicas_casuales

CARPETA = os.environ.get("JARVIS_CARPETA", "jarvis")
# v2: sin tareas tipo escuela ("clasifica esta oración" -> "Oración
# declarativa"), que lo confundían al platicar. La v1 se borra.
DESTINO = os.path.join(CARPETA, "platicas", "alpaca_es_v2.txt")
VIEJO = os.path.join(CARPETA, "platicas", "alpaca_es.txt")
CASUALES = os.path.join(CARPETA, "platicas", "casuales.txt")
REPETIR_CASUALES = 5     # pesan más: son pocas pero son lo más importante
TAREAS = re.compile(
    r"^(clasifi|categori|identifi|reescrib|reformul|edit|corrig|convier|"
    r"cambi|transform|tradu|dad[oa]s? |analiz|determin|evalú|encuentr|"
    r"orden|agreg|elimin|reemplaz|complet|extra|etiquet|resum|parafrase|"
    r"rellen|sustitu|separ|divid|combin|une |calcul|cuent|halla|busca|"
    r"selecci|indic|marca|compar)", re.I)
MAXIMO = int(os.environ.get("JARVIS_MAX_PLATICAS", 20000))
MAX_PREGUNTA = 300      # letras
MAX_RESPUESTA = 280     # letras (~60 piezas del tokenizador)


def limpiar(texto):
    return " ".join(str(texto or "").split())


def es_tarea(pregunta, respuesta):
    """Tareas de escuela (clasificar, reescribir...) o respuestas de 1-3
    palabras tipo etiqueta: no le enseñan a platicar."""
    p = pregunta.lower()
    return (bool(TAREAS.match(pregunta)) or "oración" in p or "frase" in p
            or len(respuesta.split()) < 4)


def escribir(ruta, platicas):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta + ".tmp", "w", encoding="utf-8") as f:
        f.write("\n\n".join(platicas) + "\n")
    os.replace(ruta + ".tmp", ruta)


def main():
    if os.path.exists(VIEJO):
        os.remove(VIEJO)
        print("🗑️ Borré alpaca_es.txt (v1, con tareas de escuela)")
    casuales = platicas_casuales(800)
    escribir(CASUALES, casuales * REPETIR_CASUALES)
    print(f"✅ {len(casuales)} pláticas casuales ×{REPETIR_CASUALES} en {CASUALES}")
    if os.path.exists(DESTINO):
        print(f"Ya tengo las pláticas de ejemplo: {DESTINO}")
        return
    from datasets import load_dataset   # solo para bajar las pláticas
    datos = load_dataset("bertin-project/alpaca-spanish", split="train")
    platicas = []
    for fila in datos:
        pregunta = limpiar(fila.get("instruction"))
        extra = limpiar(fila.get("input"))
        if extra:
            pregunta = f"{pregunta} {extra}"
        respuesta = limpiar(fila.get("output"))
        if (not pregunta or not respuesta or len(pregunta) > MAX_PREGUNTA
                or len(respuesta) > MAX_RESPUESTA
                or "Tú:" in pregunta + respuesta
                or "Jarvis:" in pregunta + respuesta
                or es_tarea(pregunta, respuesta)):
            continue
        platicas.append(f"Tú: {pregunta}\nJarvis: {respuesta}")
    random.Random(0).shuffle(platicas)
    platicas = platicas[:MAXIMO]
    escribir(DESTINO, platicas)
    print(f"✅ {len(platicas):,} pláticas de ejemplo en {DESTINO}")


if __name__ == "__main__":
    main()
