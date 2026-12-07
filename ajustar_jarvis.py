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
PASOS = int(os.environ.get("JARVIS_PASOS_PLATICA", 1500 if EN_GPU else 150))
LOTE = int(os.environ.get("JARVIS_LOTE", 8 if EN_GPU else 4))
TASA = 1e-4              # más chiquita que al leer (3e-4)
PARTE_LIBRO = 0.3        # 30% libro, 70% pláticas
MB_LIBRO = float(os.environ.get("JARVIS_MB_LIBRO", 5))  # muestra de libros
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


def leer_libro(mb=None):
    """Una muestra de jarvis/libros/ (Mileen 2.3: ya no todo, que son GB):
    un pedazo de cada archivo hasta juntar `mb` MB."""
    mb = mb or MB_LIBRO
    rutas = sorted(glob.glob(os.path.join(CARPETA, "libros", "*.txt")))
    if not rutas:
        return ""
    por_archivo = int(mb * 1e6 / len(rutas))
    partes = []
    for ruta in rutas:
        with open(ruta, encoding="utf-8") as f:
            t = f.read(por_archivo)
        i, fin = t.find("*** START OF"), t.find("*** END OF")
        if i != -1:
            t = t[t.find("\n", i) + 1:fin if fin != -1 else None]
        partes.append(t.replace("\r\n", "\n"))
    return "\n\n".join(partes)


def platicas_con_pesos(tok, platicas):
    """Mileen 2.3: tokens de las pláticas + un peso por token.
    Peso 1 SOLO en lo que contesta Jarvis (y su salto de línea, que es su
    "ya terminé"). Lo que dices tú y la etiqueta "Jarvis:" pesan 0: Jarvis
    aprende a CONTESTAR, no a imitar tus preguntas."""
    ids, pesos = [], []
    for platica in platicas:
        for linea in platica.split("\n"):
            if linea.startswith("Jarvis:"):
                partes = [("Jarvis:", 0.0), (linea[7:] + "\n", 1.0)]
            else:
                partes = [(linea + "\n", 0.0)]
            for texto, peso in partes:
                t = tok.codificar(texto)
                ids += t
                pesos += [peso] * len(t)
        t = tok.codificar("\n")
        ids += t
        pesos += [0.0] * len(t)
    return ids, pesos


def responder(modelo, tok, historia, temperatura=0.7):
    """Le da la plática hasta ahora + 'Jarvis:' y deja que conteste
    hasta el primer salto de línea (ahí termina su turno)."""
    saltos = {i for i, p in enumerate(tok.vocabulario) if "\n" in p}
    inicio = tok.codificar(historia + "\nJarvis:")
    ids = modelo.generar(inicio, cuantos=60, temperatura=temperatura,
                         parar_en=saltos)
    return tok.decodificar(ids[len(inicio):]).strip()


def ajustar(cargar, guardar, crear_optimizador, entrenar_ronda, pasos, lote):
    """Comparte los datos, los checkpoints y las muestras entre calculadoras."""
    if pasos < 0 or lote < 1:
        raise ValueError("JARVIS_PASOS_PLATICA debe ser >= 0 y JARVIS_LOTE >= 1.")
    tok = Tokenizador.cargar(os.path.join(CARPETA, "tokenizador.json"))
    ruta_base = os.path.join(CARPETA, "jarvis_v0.npz")
    ruta = os.path.join(CARPETA, "jarvis_platica.npz")
    ruta_progreso = os.path.join(CARPETA, "progreso_platica.json")

    hechos_antes = 0
    # Si el Jarvis grande (v0) avanzó desde la última vez, se vuelve a
    # partir de él: así el que platica siempre trae lo último que aprendió
    # leyendo. Las pláticas no se pierden: se le vuelven a enseñar todas.
    base_pasos = None
    try:
        datos_base = np.load(ruta_base)
        base_pasos = int(datos_base["pasos"]) if "pasos" in datos_base else None
    except (OSError, ValueError):
        pass
    if os.path.exists(ruta) and base_pasos is not None:
        try:
            with open(ruta_progreso, encoding="utf-8") as f:
                base_antes = json.load(f).get("base_pasos")
        except (OSError, ValueError):
            base_antes = None
        if base_antes != base_pasos:
            os.replace(ruta, ruta.replace(".npz", "_anterior.npz"))
            if os.path.exists(ruta_progreso):
                os.remove(ruta_progreso)
            print(f"🔄 Jarvis v0 va en el paso {base_pasos:,} (el que platica "
                  f"era del {base_antes}): parto otra vez del v0 nuevo.")
    if os.path.exists(ruta):
        modelo = cargar(ruta)
        if modelo.config["vocabulario"] != len(tok.vocabulario):
            # Es de antes de cambiar el tokenizador: se respalda y se empieza
            # otra vez desde el Jarvis grande (que ya usa el tokenizador nuevo).
            viejo = modelo.config["vocabulario"]
            os.replace(ruta, ruta.replace(".npz", f"_respaldo_vocab{viejo}.npz"))
            if os.path.exists(ruta_progreso):
                os.remove(ruta_progreso)
            print(f"♻️ jarvis_platica era del tokenizador de {viejo} piezas: "
                  "lo respaldé y empiezo desde Jarvis v0.")
    if os.path.exists(ruta):
        if os.path.exists(ruta_progreso):
            with open(ruta_progreso, encoding="utf-8") as f:
                hechos_antes = json.load(f)["pasos_hechos"]
        print(f"🗣️ Jarvis platicador encontrado: sigue desde el paso "
              f"{hechos_antes:,}")
    else:
        modelo = cargar(ruta_base)
        print("📖→🗣️ Partiendo de Jarvis v0 (el que sabe leer)")

    platicas = leer_platicas()
    libro = tok.codificar(leer_libro())
    t_platicas, p_platicas = platicas_con_pesos(tok, platicas)
    # Repetir las pláticas hasta que sean ~70% de lo que ve.
    veces = max(1, round(len(libro) * (1 - PARTE_LIBRO) / PARTE_LIBRO
                         / max(len(t_platicas), 1)))
    tokens = libro + t_platicas * veces
    pesos = [1.0] * len(libro) + p_platicas * veces   # el libro sí cuenta
    print(f"Mezcla: {len(libro):,} tokens de libro + pláticas ×{veces} "
          f"(de las pláticas solo cuentan las respuestas de Jarvis)\n")

    optim = crear_optimizador(modelo, TASA)
    bloque = max(pasos // 3, 1)
    t0 = time.time()
    for ronda, inicio in enumerate(range(0, pasos, bloque)):
        en_ronda = min(bloque, pasos - inicio)
        entrenar_ronda(modelo, tokens, pasos=en_ronda, lote=lote, tasa=TASA,
                       avisar_cada=max(en_ronda // 2, 1),
                       semilla=10_000 + hechos_antes + ronda, optim=optim,
                       pesos=pesos)
        hechos = hechos_antes + inicio + en_ronda
        temporal = ruta.replace(".npz", ".tmp.npz")
        guardar(modelo, temporal)
        os.replace(temporal, ruta)
        with open(ruta_progreso + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"pasos_hechos": hechos, "base_pasos": base_pasos}, f)
        os.replace(ruta_progreso + ".tmp", ruta_progreso)
        print(f"--- {hechos:,} pasos · {time.time() - t0:.0f} s · "
              "💾 guardado · así contesta ahora:")
        for pregunta in PRUEBAS:
            print(f"   Tú: {pregunta}\n   Jarvis: "
                  f"{responder(modelo, tok, 'Tú: ' + pregunta)}")
        print()

    print("✅ Listo. Para platicar:  !python hablar_jarvis.py")


def main():
    print("Calculadora:", "GPU (CuPy) 🚀" if EN_GPU else "CPU (NumPy)")
    ajustar(GPT.cargar, GPT.guardar,
            lambda modelo, tasa: AdamW(modelo.parametros(), tasa=tasa),
            entrenar, PASOS, LOTE)


if __name__ == "__main__":
    main()
