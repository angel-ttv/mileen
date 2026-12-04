"""Baja MILES de pláticas de ejemplo en español para enseñarle a Jarvis a
contestar (en vez de escribir como Wikipedia).

Fuente: bertin-project/alpaca-spanish (Hugging Face, licencia CC BY 4.0):
~52 mil pares de "pregunta → respuesta" traducidos al español.

Las guarda en  jarvis/platicas/alpaca_es.txt  con el formato de siempre:

    Tú: ¿Qué significa DNA?
    Jarvis: DNA significa ácido desoxirribonucleico.

Solo se queda con respuestas cortas y de una línea (Jarvis termina su turno
en el salto de línea y contesta máximo ~60 piezas).

    %env JARVIS_CARPETA=/content/drive/MyDrive/jarvis
    !python bajar_platicas.py
"""
import os
import random

CARPETA = os.environ.get("JARVIS_CARPETA", "jarvis")
DESTINO = os.path.join(CARPETA, "platicas", "alpaca_es.txt")
MAXIMO = int(os.environ.get("JARVIS_MAX_PLATICAS", 20000))
MAX_PREGUNTA = 300      # letras
MAX_RESPUESTA = 280     # letras (~60 piezas del tokenizador)


def limpiar(texto):
    return " ".join(str(texto or "").split())


def main():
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
                or "Jarvis:" in pregunta + respuesta):
            continue
        platicas.append(f"Tú: {pregunta}\nJarvis: {respuesta}")
    random.Random(0).shuffle(platicas)
    platicas = platicas[:MAXIMO]
    os.makedirs(os.path.dirname(DESTINO), exist_ok=True)
    temporal = DESTINO + ".tmp"
    with open(temporal, "w", encoding="utf-8") as f:
        f.write("\n\n".join(platicas) + "\n")
    os.replace(temporal, DESTINO)
    print(f"✅ {len(platicas):,} pláticas de ejemplo en {DESTINO}")


if __name__ == "__main__":
    main()
