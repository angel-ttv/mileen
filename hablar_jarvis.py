"""Platica con Jarvis v0 (después de correr entrenar_jarvis.py).

    !python hablar_jarvis.py

Escribe el inicio de algo y Jarvis lo continúa. 'salir' para terminar.
Ojo: Jarvis v0 aprendió a escribir, todavía no a conversar. Continúa tu
texto con lo que leyó; para platicar hace falta entrenarlo con pláticas.
"""
import os

from gpt import GPT
from tokenizador import Tokenizador

CARPETA = os.environ.get("JARVIS_CARPETA", "jarvis")


def main():
    tok = Tokenizador.cargar(os.path.join(CARPETA, "tokenizador.json"))
    modelo = GPT.cargar(os.path.join(CARPETA, "jarvis_v0.npz"))
    print(f"Jarvis v0 listo ({modelo.cuantos_parametros():,} parámetros).")
    temperatura = 0.8
    while True:
        texto = input("\nTú: ").strip()
        if texto.lower() == "salir":
            break
        if texto.startswith("/temp "):
            temperatura = float(texto.split()[1])
            print(f"(temperatura = {temperatura})")
            continue
        ids = modelo.generar(tok.codificar(texto), cuantos=80,
                             temperatura=temperatura)
        print("Jarvis:", tok.decodificar(ids))


if __name__ == "__main__":
    main()