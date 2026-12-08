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


# v3: pláticas escritas por PERSONAS (no traducidas por máquina), con
# respuestas más completas (2-4 frases) y de varias vueltas.
HUMANAS = os.path.join(CARPETA, "platicas", "humanas_es_v3.txt")
MAX_HUMANA = 1200       # letras por respuesta de Jarvis (la mitad de oasst2 pasa)
MAX_PLATICA = 2000      # letras por plática (~500 piezas: cabe en el contexto de 512)


def una_linea(texto):
    """Jarvis termina su turno en el salto de línea: todo va en una línea.
    Las listas ("1. …\n2. …") quedan como "1. … 2. …"."""
    texto = re.sub(r"[*#`_]+", "", str(texto or ""))       # sin markdown
    return " ".join(texto.split())


def hilos_oasst():
    """OpenAssistant oasst2 (Apache 2.0): pláticas reales en español escritas
    y calificadas por voluntarios. Se queda con la MEJOR respuesta (rank 0) de
    cada turno y arma la plática desde el principio."""
    from datasets import load_dataset
    filas = load_dataset("OpenAssistant/oasst2", split="train")
    por_id, hijos = {}, {}
    for f in filas:
        if f["lang"] != "es" or f["deleted"] or f["review_result"] is False:
            continue
        por_id[f["message_id"]] = f
        hijos.setdefault(f["parent_id"], []).append(f["message_id"])
    platicas = []
    for mid, f in por_id.items():
        # Una plática por cada respuesta "hoja" buena: de ahí sube a la raíz.
        if f["role"] != "assistant" or f["rank"] not in (0, None):
            continue
        if any(por_id[h]["role"] == "prompter" for h in hijos.get(mid, [])
               if h in por_id and hijos.get(h)):
            continue                     # no es la última vuelta: la arma otra
        cadena, actual, ok = [], f, True
        while actual is not None:
            if actual["role"] == "assistant" and actual["rank"] not in (0, None):
                ok = False
                break
            cadena.append(actual)
            actual = por_id.get(actual["parent_id"])
        if not ok or cadena[-1]["role"] != "prompter":
            continue
        cadena.reverse()
        vueltas = []
        for m in cadena:
            texto = una_linea(m["text"])
            if not texto or "Tú:" in texto or "Jarvis:" in texto:
                vueltas = []
                break
            if m["role"] == "assistant" and len(texto) > MAX_HUMANA:
                break                     # respuesta muy larga: corta ahí
            quien = "Jarvis" if m["role"] == "assistant" else "Tú"
            vueltas.append(f"{quien}: {texto}")
        # Que termine en Jarvis y quepa en su memoria (quita vueltas viejas).
        while vueltas and not vueltas[-1].startswith("Jarvis:"):
            vueltas.pop()
        while vueltas and len("\n".join(vueltas)) > MAX_PLATICA:
            vueltas = vueltas[2:]
        if len(vueltas) >= 2 and vueltas[0].startswith("Tú:"):
            platicas.append("\n".join(vueltas))
    return platicas


def pares_aya():
    """Aya (Cohere, Apache 2.0): preguntas y respuestas escritas por personas
    en español."""
    from datasets import load_dataset
    filas = load_dataset("CohereLabs/aya_dataset", split="train")
    pares = []
    for f in filas:
        if f["language_code"] != "spa":
            continue
        pregunta, respuesta = una_linea(f["inputs"]), una_linea(f["targets"])
        if (not pregunta or not respuesta or len(pregunta) > MAX_PREGUNTA
                or len(respuesta) > MAX_HUMANA or es_tarea(pregunta, respuesta)
                or "Tú:" in pregunta + respuesta or "Jarvis:" in pregunta + respuesta):
            continue
        pares.append(f"Tú: {pregunta}\nJarvis: {respuesta}")
    return pares


def bajar_humanas():
    if os.path.exists(HUMANAS):
        print(f"Ya tengo las pláticas humanas: {HUMANAS}")
        return
    platicas = []
    for nombre, fuente in (("OpenAssistant", hilos_oasst), ("Aya", pares_aya)):
        try:
            nuevas = fuente()
            print(f"✅ {len(nuevas):,} pláticas de {nombre}")
            platicas += nuevas
        except Exception as e:            # que una fuente caída no frene todo
            print(f"⚠️ No pude bajar {nombre}: {e}")
    if platicas:
        random.Random(0).shuffle(platicas)
        escribir(HUMANAS, platicas * 2)   # pesan doble: son las mejores
        print(f"✅ {len(platicas):,} pláticas humanas en {HUMANAS}")


def main():
    bajar_humanas()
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
