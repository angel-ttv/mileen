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
"""
import glob
import os
import time
import urllib.request

import numpy as np

from gpt import GPT, AdamW, entrenar
from tensor import EN_GPU
from tokenizador import Tokenizador

# --------------------------------------------------------------- ajustes
# Libros de autores que murieron hace siglos (dominio público).
LIBROS = {
    "Don Quijote (Cervantes)":
        "https://www.gutenberg.org/cache/epub/2000/pg2000.txt",
}
# Pon aquí .txt con tus notas y pláticas. .gitignore evita que se suban a
# GitHub: tu repo es público y lo personal es solo de Jarvis.
CARPETA_TUYA = "mis_textos"
REPETIR_TUYOS = 3               # tus textos cuentan 3 veces más
CARPETA_SALIDA = "jarvis"
TAMANO_VOCAB = 2000

if EN_GPU:   # Colab con GPU: el Jarvis "grande"
    CONFIG = dict(contexto=128, d=256, capas=4, cabezas=4)
    PASOS, LOTE, TASA = 3000, 32, 3e-4
else:        # sin GPU: uno chiquito para probar que todo funciona
    CONFIG = dict(contexto=64, d=96, capas=2, cabezas=4)
    PASOS, LOTE, TASA = 300, 8, 1e-3
INICIOS = ["En un lugar", "Jarvis,", "Dijo Sancho"]


def bajar_libro(nombre, url):
    ruta = os.path.join(CARPETA_SALIDA, "libros",
                        url.rsplit("/", 1)[-1])
    if not os.path.exists(ruta):
        print(f"Bajando {nombre}...")
        urllib.request.urlretrieve(url, ruta)
    texto = open(ruta, encoding="utf-8").read()
    # Quitar el aviso legal de Gutenberg del principio y del final.
    inicio = texto.find("*** START OF")
    fin = texto.find("*** END OF")
    if inicio != -1 and fin != -1:
        texto = texto[texto.find("\n", inicio) + 1:fin]
    return texto.replace("\r\n", "\n")


def juntar_texto():
    partes = []
    for nombre, url in LIBROS.items():
        try:
            partes.append(bajar_libro(nombre, url))
        except Exception as error:  # noqa: BLE001
            print(f"No se pudo bajar {nombre}: {error}")
    tuyos = sorted(glob.glob(os.path.join(CARPETA_TUYA, "*.txt")))
    for ruta in tuyos:
        partes.extend([open(ruta, encoding="utf-8").read()] * REPETIR_TUYOS)
    print(f"Textos tuyos: {len(tuyos)} archivo(s) en {CARPETA_TUYA}/")
    texto = "\n\n".join(partes)
    if len(texto) < 10_000:
        raise SystemExit("Muy poco texto. Revisa tu internet o agrega .txt "
                         f"a {CARPETA_TUYA}/.")
    return texto


def main():
    os.makedirs(os.path.join(CARPETA_SALIDA, "libros"), exist_ok=True)
    os.makedirs(CARPETA_TUYA, exist_ok=True)
    print("Calculadora:", "GPU (CuPy) 🚀" if EN_GPU else "CPU (NumPy)")

    texto = juntar_texto()
    print(f"Texto total: {len(texto) / 1e6:.1f} millones de letras")

    t0 = time.time()
    tok = Tokenizador().entrenar(texto, tamano=TAMANO_VOCAB)
    tokens = tok.codificar(texto)
    tok.guardar(os.path.join(CARPETA_SALIDA, "tokenizador.json"))
    print(f"Tokenizador: {len(tok.vocabulario)} piezas, {len(tokens):,} "
          f"tokens ({time.time() - t0:.0f} s)")

    modelo = GPT(vocabulario=len(tok.vocabulario), **CONFIG)
    print(f"Jarvis v0: {modelo.cuantos_parametros():,} parámetros\n")

    ruta_modelo = os.path.join(CARPETA_SALIDA, "jarvis_v0.npz")
    optim = AdamW(modelo.parametros(), tasa=TASA)
    bloque = max(PASOS // 6, 1)
    t0 = time.time()
    for ronda in range(PASOS // bloque):
        entrenar(modelo, tokens, pasos=bloque, lote=LOTE, tasa=TASA,
                 avisar_cada=max(bloque // 2, 1), semilla=ronda,
                 optim=optim)
        modelo.guardar(ruta_modelo)
        hechos = (ronda + 1) * bloque
        print(f"--- {hechos}/{PASOS} pasos · {time.time() - t0:.0f} s · "
              "así escribe Jarvis ahora:")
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