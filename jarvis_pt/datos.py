"""Tokens de Jarvis archivo por archivo, sin llenar la RAM.

Antes: se juntaba TODO el texto (2+ GB) en memoria, se le sacaba una huella
y, si cambiaba una sola letra (por ejemplo, lo que Jarvis investiga en la
página), se volvía a convertir TODO a tokens. Eso pasaba de 30 GB de RAM y
Google mataba el entrenamiento (oom-kill).

Ahora: cada archivo tiene su propia huella y sus propios tokens guardados en
cerebro/tokens_archivos/. Si cambia investigado.txt, solo ese archivo chico
se vuelve a convertir. El C++ lee directo del archivo, sin pasar por Python.
"""
import glob
import hashlib
import os
import subprocess
import tempfile

import numpy as np

import entrenar_jarvis as ej
import tokenizador_rapido as tr

CARPETA = ej.CARPETA_SALIDA
CACHE = os.path.join(CARPETA, "tokens_archivos")
SEPARADOR = "\n\n"   # el mismo con el que antes se juntaban los textos


def _huella_archivo(ruta, huella_tok):
    h = hashlib.md5(huella_tok)
    with open(ruta, "rb") as f:
        for pedazo in iter(lambda: f.read(8 << 20), b""):
            h.update(pedazo)
    return h.hexdigest()[:16]


def _codificar_archivo(tok, ruta_tok, ruta):
    """Archivo -> tokens uint16. Usa C++ leyendo el archivo directo."""
    if tr.compilar():
        with tempfile.TemporaryDirectory() as carpeta:
            salida = os.path.join(carpeta, "tokens.bin")
            r = subprocess.run([tr.PROGRAMA, ruta_tok, ruta, salida],
                               capture_output=True, text=True)
            if r.returncode == 0:
                return np.fromfile(salida, dtype=np.uint16)
            print("El tokenizador de C++ falló:", r.stderr.strip())
    # Sin C++: Python, por pedazos para no llenar la RAM.
    pedazos = []
    with open(ruta, encoding="utf-8", errors="replace") as f:
        resto = ""
        while True:
            bloque = f.read(10_000_000)
            if not bloque:
                break
            texto = resto + bloque
            corte = texto.rfind(" ")   # cortar antes de " palabra"
            corte = corte if corte > 0 else len(texto)
            pedazos.append(np.array(tok.codificar(texto[:corte]), dtype=np.uint16))
            resto = texto[corte:]
        if resto:
            pedazos.append(np.array(tok.codificar(resto), dtype=np.uint16))
    return np.concatenate(pedazos) if pedazos else np.zeros(0, np.uint16)


def _tokens_de(tok, ruta_tok, huella_tok, ruta, usados):
    nombre = f"{_huella_archivo(ruta, huella_tok)}.npy"
    usados.add(nombre)
    guardado = os.path.join(CACHE, nombre)
    if os.path.exists(guardado):
        return np.load(guardado, mmap_mode="r")
    print(f"   🔤 convirtiendo {os.path.basename(ruta)}...", flush=True)
    ids = _codificar_archivo(tok, ruta_tok, ruta)
    np.save(guardado + ".tmp.npy", ids)
    os.replace(guardado + ".tmp.npy", guardado)
    return ids


def _archivos():
    """Los mismos textos y en el mismo orden que ej.juntar_texto()."""
    libros_dir = os.path.join(CARPETA, "libros")
    descargados = []
    for nombre, urls in ej.LIBROS.items():
        try:
            texto = ej.bajar_libro(nombre, urls)   # libro chico, sin avisos
        except Exception as error:  # noqa: BLE001
            print(f"No se pudo bajar {nombre}: {error}")
            continue
        limpio = os.path.join(CACHE, "limpio_" + "".join(
            c if c.isalnum() else "_" for c in nombre) + ".txt")
        with open(limpio, "w", encoding="utf-8", newline="") as f:
            f.write(texto)
        descargados.append(limpio)
    propios = {"".join(c if c.isalnum() else "_" for c in n) + ".txt"
               for n in ej.LIBROS}
    otros = [r for r in sorted(glob.glob(os.path.join(libros_dir, "*.txt")))
             if os.path.basename(r) not in propios]
    tuyos = sorted(glob.glob(os.path.join(ej.CARPETA_TUYA, "*.txt")))
    print(f"Textos tuyos: {len(tuyos)} archivo(s) en {ej.CARPETA_TUYA}/")
    return descargados + otros + tuyos * ej.REPETIR_TUYOS


def tokens_y_letras(tok, ruta_tok):
    """Regresa (tokens int32, letras aprox.) sin juntar el texto en RAM."""
    os.makedirs(CACHE, exist_ok=True)
    with open(ruta_tok, "rb") as f:
        huella_tok = f.read()
    sep = np.array(tok.codificar(SEPARADOR), dtype=np.uint16)
    archivos = _archivos()
    usados, partes, letras = set(), [], 0
    for i, ruta in enumerate(archivos):
        if i:
            partes.append(sep)
        partes.append(_tokens_de(tok, ruta_tok, huella_tok, ruta, usados))
        letras += os.path.getsize(ruta)
    if not partes:
        raise SystemExit("No hay texto. Revisa cerebro/libros/.")
    tokens = np.concatenate(partes).astype(np.int32)
    # Borrar tokens de versiones viejas de archivos (ej. investigado.txt).
    for viejo in glob.glob(os.path.join(CACHE, "*.npy")):
        if os.path.basename(viejo) not in usados:
            os.remove(viejo)
    # Los tokens_*.npy del método viejo ya no se usan (cada uno ~1 GB).
    for viejo in glob.glob(os.path.join(CARPETA, "tokens_*.npy")):
        os.remove(viejo)
    return tokens, letras
