"""Entrena a Jarvis v0 con Mileen 1.0. Hecho para Google Colab con GPU.

En Colab:
    !git clone https://github.com/angel-ttv/mileen.git
    %cd mileen
    !python entrenar_jarvis.py

Qué hace:
  1. Baja libros en español de dominio público (para aprender el idioma).
  2. Agrega tus textos de la carpeta mis_textos/ (para aprender tu estilo).
  3. Entrena el tokenizador con todo ese texto.
  4. Entrena el GPT y cada rato muestra qué ya sabe escribir.
  5. Guarda todo en la carpeta jarvis/ (tokenizador + modelo).

Memoria (se guarda solo):
  - Cada ronda guarda a Jarvis. Si Colab se corta, lo pierdes a lo mucho una
    ronda.
  - Si ya existe un Jarvis guardado, NO empieza de cero: lo carga y sigue
    aprendiendo desde donde se quedó (y usa el mismo tokenizador).
  - Para que sobreviva aunque Colab se borre, guárdalo en tu Google Drive:
        from google.colab import drive; drive.mount('/content/drive')
        %env JARVIS_CARPETA=/content/drive/MyDrive/jarvis
  - Para empezar de cero de verdad: borra esa carpeta.
"""
import glob
import hashlib
import json
import os
import re
import time
import urllib.request

import numpy as np

from gpt import GPT, AdamW, entrenar, evaluar, tasa_coseno
from tensor import EN_GPU, MEDIA, xp
from tokenizador import Tokenizador

# --------------------------------------------------------------- ajustes
# Libros de autores que murieron hace siglos (dominio público).
# Varias direcciones por libro: si una falla (Gutenberg a veces rechaza a
# Colab con "503"), prueba la siguiente.
LIBROS = {
    "Don Quijote (Cervantes)": [
        "https://www.gutenberg.org/cache/epub/2000/pg2000.txt",
        "https://www.gutenberg.org/ebooks/2000.txt.utf-8",
        "https://www.gutenberg.org/files/2000/2000-0.txt",
        "https://gutenberg.pglaf.org/2/0/0/2000/2000-0.txt",
        "https://aleph.gutenberg.org/2/0/0/2000/2000-0.txt",
    ],
}
# Pon aquí .txt con tus notas y pláticas. .gitignore evita que se suban a
# GitHub: tu repo es público y lo personal es solo de Jarvis.
# Dónde vive Jarvis. En Colab apúntalo a tu Drive (ver arriba).
CARPETA_SALIDA = os.environ.get("JARVIS_CARPETA", "jarvis")
CARPETA_TUYA = os.path.join(CARPETA_SALIDA, "mis_textos")
REPETIR_TUYOS = 3               # tus textos cuentan 3 veces más
TAMANO_VOCAB = 2000

if EN_GPU:   # Colab con GPU: el Jarvis "grande"
    CONFIG = dict(contexto=128, d=256, capas=4, cabezas=4)
    PASOS, LOTE, TASA = 3000, 32, 3e-4
else:        # sin GPU: uno chiquito para probar que todo funciona
    CONFIG = dict(contexto=64, d=96, capas=2, cabezas=4)
    PASOS, LOTE, TASA = 300, 8, 1e-3
# Puedes cambiar los pasos sin tocar el código:  %env JARVIS_PASOS=8000
PASOS = int(os.environ.get("JARVIS_PASOS", PASOS))
LOTE = int(os.environ.get("JARVIS_LOTE", LOTE))
# Lotes acumulados (Mileen 1.6): para un Jarvis grande que no cabe con lote
# grande. Ej. JARVIS_LOTE=8 + JARVIS_ACUMULAR=8 aprende como lote de 64.
#   %env JARVIS_ACUMULAR=8
ACUMULAR = int(os.environ.get("JARVIS_ACUMULAR", 1))
# Tasa de aprendizaje que baja poco a poco (coseno) de TASA a TASA/10.
# META = en qué paso total llega al mínimo. Si se acaba la META, se queda
# en el mínimo (sigue aprendiendo, pero fino).   %env JARVIS_META=150000
TASA = float(os.environ.get("JARVIS_TASA", TASA))
META = int(os.environ.get("JARVIS_META", 150_000))
CALENTAR = 300            # pasos de subida suave si el optimizador es nuevo
PRUEBA = 0.005            # el 0.5% final del texto nunca se usa para aprender
INICIOS = ["En un lugar", "Jarvis,", "Dijo Sancho"]


def bajar_libro(nombre, urls):
    archivo = "".join(c if c.isalnum() else "_" for c in nombre) + ".txt"
    ruta = os.path.join(CARPETA_SALIDA, "libros", archivo)
    if not os.path.exists(ruta):
        print(f"Bajando {nombre}...")
        ultimo_error = None
        for intento in range(3):
            for url in urls:
                try:
                    pedido = urllib.request.Request(
                        url, headers={"User-Agent": "Mileen/1.0 (estudio)"})
                    with urllib.request.urlopen(pedido, timeout=60) as r:
                        datos = r.read().decode("utf-8", errors="replace")
                    if len(datos) > 10_000:
                        with open(ruta, "w", encoding="utf-8") as f:
                            f.write(datos)
                        break
                except Exception as error:  # noqa: BLE001
                    ultimo_error = error
                    print(f"   {url.split('/')[2]}: {error}")
            if os.path.exists(ruta):
                break
            time.sleep(10 * (intento + 1))
        if not os.path.exists(ruta):
            raise RuntimeError(ultimo_error)
    texto = open(ruta, encoding="utf-8").read()
    # Quitar el aviso legal de Gutenberg del principio y del final.
    inicio = texto.find("*** START OF")
    fin = texto.find("*** END OF")
    if inicio != -1 and fin != -1:
        texto = texto[texto.find("\n", inicio) + 1:fin]
    return texto.replace("\r\n", "\n")


def juntar_texto():
    partes = []
    for nombre, urls in LIBROS.items():
        try:
            partes.append(bajar_libro(nombre, urls))
        except Exception as error:  # noqa: BLE001
            print(f"No se pudo bajar {nombre}: {error}")
    # También cualquier .txt que subas a mano a jarvis/libros/.
    for ruta in sorted(glob.glob(os.path.join(CARPETA_SALIDA, "libros", "*.txt"))):
        if os.path.basename(ruta) not in {"".join(c if c.isalnum() else "_"
                                                 for c in n) + ".txt"
                                         for n in LIBROS}:
            partes.append(open(ruta, encoding="utf-8").read())
    tuyos = sorted(glob.glob(os.path.join(CARPETA_TUYA, "*.txt")))
    for ruta in tuyos:
        partes.extend([open(ruta, encoding="utf-8").read()] * REPETIR_TUYOS)
    print(f"Textos tuyos: {len(tuyos)} archivo(s) en {CARPETA_TUYA}/")
    texto = "\n\n".join(partes)
    if len(texto) < 10_000:
        raise SystemExit("Muy poco texto. Revisa tu internet o agrega .txt "
                         f"a {CARPETA_TUYA}/.")
    return texto


def tokens_con_memoria(tok, texto, ruta_tok):
    """Convierte el texto a tokens UNA sola vez y lo guarda en la carpeta de
    Jarvis (tu Drive). La próxima vez, si el texto y el tokenizador son los
    mismos, solo lo carga: 200 MB pasan de ~20 minutos a segundos.

    La "huella" (hash) es como la huella digital del texto: si cambia una
    sola letra o el tokenizador, la huella cambia y se vuelve a calcular."""
    huella = hashlib.md5(texto.encode("utf-8"))
    huella.update(open(ruta_tok, "rb").read())
    ruta = os.path.join(CARPETA_SALIDA, f"tokens_{huella.hexdigest()[:12]}.npy")
    if os.path.exists(ruta):
        print("⚡ Tokens ya calculados: cargando de la carpeta de Jarvis")
        return np.load(ruta).astype(np.int32)
    # Primero con el tokenizador de C++ (tokenizar.cpp): ~100 veces más rápido.
    from tokenizador_rapido import codificar_rapido
    t0 = time.time()
    ids = codificar_rapido(ruta_tok, texto)
    if ids is not None:
        print(f"⚡ Tokens con C++ en {time.time() - t0:.0f} s")
        for viejo in glob.glob(os.path.join(CARPETA_SALIDA, "tokens_*.npy")):
            os.remove(viejo)
        np.save(ruta, ids)
        return ids.astype(np.int32)
    if len(texto) > 5_000_000:
        print("Convirtiendo el texto a tokens con Python (puede tardar)...")
    # Por pedazos de 10 millones de letras: así no se acaba la RAM de Colab
    # con textos grandes. Se corta siempre antes de un " palabra" para que
    # quede exactamente igual que convertirlo todo de una vez.
    pedazos, inicio, PASO = [], 0, 10_000_000
    corte = re.compile(r"\S \S")
    while inicio < len(texto):
        m = corte.search(texto, inicio + PASO)
        fin = m.start() + 1 if m else len(texto)
        pedazos.append(np.array(tok.codificar(texto[inicio:fin]),
                                dtype=np.uint16))   # cabe hasta 65,535
        inicio = fin
        print(f"   {100 * inicio / len(texto):.0f}%", flush=True)
    ids = np.concatenate(pedazos)
    # Los tokens de textos viejos ya no sirven: se borran para ahorrar espacio.
    for viejo in glob.glob(os.path.join(CARPETA_SALIDA, "tokens_*.npy")):
        os.remove(viejo)
    np.save(ruta, ids)
    return ids.astype(np.int32)


def guardar_seguro(modelo, ruta_modelo, ruta_progreso, hechos):
    """Guarda primero en un archivo temporal y luego lo cambia de nombre.
    Así, si Colab se corta a medio guardar, el Jarvis anterior no se daña."""
    temporal = ruta_modelo.replace(".npz", ".tmp.npz")
    modelo.guardar(temporal)
    os.replace(temporal, ruta_modelo)
    with open(ruta_progreso, "w") as f:
        json.dump({"pasos_hechos": hechos}, f)


def main():
    os.makedirs(os.path.join(CARPETA_SALIDA, "libros"), exist_ok=True)
    os.makedirs(CARPETA_TUYA, exist_ok=True)
    print("Calculadora:", "GPU (CuPy) 🚀" if EN_GPU else "CPU (NumPy)",
          "· media precisión (fp16) ⚡" if MEDIA else "")

    texto = juntar_texto()
    print(f"Texto total: {len(texto) / 1e6:.1f} millones de letras")

    ruta_tok = os.path.join(CARPETA_SALIDA, "tokenizador.json")
    ruta_modelo = os.path.join(CARPETA_SALIDA, "jarvis_v0.npz")
    ruta_progreso = os.path.join(CARPETA_SALIDA, "progreso.json")
    ruta_optim = os.path.join(CARPETA_SALIDA, "optimizador_v0.npz")

    t0 = time.time()
    if os.path.exists(ruta_tok):
        # Ya tiene "diccionario": se reusa. Si lo cambiáramos, los números
        # dejarían de significar lo mismo y Jarvis se confundiría.
        tok = Tokenizador.cargar(ruta_tok)
        print("Tokenizador: reusando el guardado")
    else:
        tok = Tokenizador().entrenar(texto, tamano=TAMANO_VOCAB)
        tok.guardar(ruta_tok)
    tokens = tokens_con_memoria(tok, texto, ruta_tok)
    with open(os.path.join(CARPETA_SALIDA, "tokens_actuales.json"), "w") as f:
        json.dump({"total": int(len(tokens))}, f)   # para el lector
    print(f"Tokenizador: {len(tok.vocabulario)} piezas, {len(tokens):,} "
          f"tokens ({time.time() - t0:.0f} s)")

    hechos_antes = 0
    if os.path.exists(ruta_modelo):
        modelo = GPT.cargar(ruta_modelo)
        if os.path.exists(ruta_progreso):
            hechos_antes = json.load(open(ruta_progreso))["pasos_hechos"]
        print(f"🧠 Jarvis encontrado: sigue desde el paso {hechos_antes:,}")
    else:
        modelo = GPT(vocabulario=len(tok.vocabulario), **CONFIG)
        print("🐣 Jarvis nuevo, empieza de cero")
    print(f"Jarvis v0: {modelo.cuantos_parametros():,} parámetros\n")

    # Texto de prueba: un pedazo que Jarvis nunca ve al aprender. Si su error
    # baja, de verdad está aprendiendo el idioma (no memorizando).
    corte = int(len(tokens) * (1 - PRUEBA))
    tokens_prueba, tokens = tokens[corte:], tokens[:corte]

    optim = AdamW(modelo.parametros(), tasa=TASA)
    calentar = CALENTAR
    if os.path.exists(ruta_optim) and optim.cargar(ruta_optim):
        calentar = 0
        print("🧭 Optimizador: sigue con su memoria")
    else:
        print(f"🧭 Optimizador: nuevo (sube la tasa suave {CALENTAR} pasos)")

    def tasa_fn(paso):
        return tasa_coseno(paso, TASA, TASA / 10, META, calentar=calentar,
                           inicio=hechos_antes)

    print(f"Tasa ahora: {tasa_fn(hechos_antes + 1):.2e} · lote {LOTE}"
          f"{f' × {ACUMULAR} acumulados' if ACUMULAR > 1 else ''} · "
          f"meta {META:,} pasos")
    print(f"Error de prueba al empezar: "
          f"{evaluar(modelo, tokens_prueba, lote=LOTE):.3f}\n")

    bloque = max(PASOS // 6, 1)
    t0 = time.time()
    for ronda in range(PASOS // bloque):
        hechos_ronda = hechos_antes + ronda * bloque
        entrenar(modelo, tokens, pasos=bloque, lote=LOTE, tasa=TASA,
                 avisar_cada=max(bloque // 2, 1),
                 semilla=hechos_antes + ronda, optim=optim,
                 tasa_fn=tasa_fn, paso_inicial=hechos_ronda,
                 acumular=ACUMULAR)
        hechos = hechos_ronda + bloque
        # Mileen 2.0: si algo salió mal (números NaN o infinitos), NO se
        # guarda: así nunca se echa a perder el Jarvis bueno que ya tienes.
        if not all(bool(xp.isfinite(p.datos).all())
                   for p in modelo.parametros()):
            print("🛑 Jarvis se descompuso en esta ronda (números inválidos).")
            print("   NO lo guardé: tu Jarvis de la ronda anterior está a salvo.")
            print("   Si usabas MILEEN_MEDIA=1, quítalo y vuelve a correr.")
            raise SystemExit(1)
        guardar_seguro(modelo, ruta_modelo, ruta_progreso, hechos)
        temporal = ruta_optim.replace(".npz", ".tmp.npz")
        optim.guardar(temporal)
        os.replace(temporal, ruta_optim)
        prueba = evaluar(modelo, tokens_prueba, lote=LOTE)
        print(f"--- {hechos:,} pasos en total · {time.time() - t0:.0f} s · "
              f"tasa {optim.tasa:.2e} · 🧪 error de prueba {prueba:.3f} · "
              "💾 guardado · así escribe Jarvis ahora:")
        for inicio in INICIOS:
            ids = modelo.generar(tok.codificar(inicio), cuantos=40,
                                 temperatura=0.8,
                                 azar=np.random.default_rng(ronda))
            print("   " + tok.decodificar(ids).replace("\n", " ")[:160])
        print()

    print(f"✅ Listo. Jarvis quedó guardado en {CARPETA_SALIDA}/")
    print("   Para platicar con él:  !python hablar_jarvis.py")


if __name__ == "__main__":
    main()