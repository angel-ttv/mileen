"""Mileen 1.3: usar el tokenizador de C++ (tokenizar.cpp) desde Python.

    from tokenizador_rapido import codificar_rapido
    ids = codificar_rapido("jarvis/tokenizador.json", texto)

- La primera vez compila tokenizar.cpp con g++ (Colab ya lo trae).
- Si algo falla (no hay g++, error al compilar...), regresa None y
  entrenar_jarvis.py usa el tokenizador de Python, que da lo mismo pero lento.
"""
import os
import subprocess
import tempfile

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
FUENTE = os.path.join(AQUI, "tokenizar.cpp")
PROGRAMA = os.path.join(AQUI, "tokenizar")


def compilar():
    """Compila tokenizar.cpp si no está compilado o si cambió."""
    if (os.path.exists(PROGRAMA)
            and os.path.getmtime(PROGRAMA) >= os.path.getmtime(FUENTE)):
        return True
    print("🔧 Compilando el tokenizador de C++...")
    # Se compila a un archivo temporal y luego se renombra: si Google apaga
    # la máquina a medio compilar, no queda un programa roto con fecha nueva
    # (eso daba "Exec format error" en el siguiente arranque).
    temporal = PROGRAMA + ".nuevo"
    r = subprocess.run(["g++", "-O2", "-std=c++17", "-o", temporal, FUENTE],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("No se pudo compilar:\n" + r.stderr[-2000:])
        return False
    os.replace(temporal, PROGRAMA)
    return True


def _borrar_programa():
    try:
        os.remove(PROGRAMA)
    except OSError:
        pass


def codificar_rapido(ruta_tokenizador, texto):
    """Texto -> arreglo de tokens (uint16), usando C++. None si no se pudo."""
    try:
        if not compilar():
            return None
        with tempfile.TemporaryDirectory() as carpeta:
            entrada = os.path.join(carpeta, "texto.txt")
            salida = os.path.join(carpeta, "tokens.bin")
            with open(entrada, "w", encoding="utf-8", newline="") as f:
                f.write(texto)
            try:
                r = subprocess.run([PROGRAMA, ruta_tokenizador, entrada, salida],
                                   capture_output=True, text=True)
            except OSError:
                # Programa roto (ej. compilación cortada): se borra y se
                # vuelve a compilar una vez.
                print("⚠️ El tokenizador de C++ estaba roto: lo recompilo")
                _borrar_programa()
                if not compilar():
                    return None
                r = subprocess.run([PROGRAMA, ruta_tokenizador, entrada, salida],
                                   capture_output=True, text=True)
            if r.returncode != 0:
                print("El tokenizador de C++ falló:", r.stderr.strip())
                return None
            return np.fromfile(salida, dtype=np.uint16)
    except FileNotFoundError:   # no hay g++ en esta compu
        return None
