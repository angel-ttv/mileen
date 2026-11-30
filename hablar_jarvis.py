"""Platica con Jarvis.

    !python hablar_jarvis.py

- Si ya corriste ajustar_jarvis.py, usa al Jarvis que PLATICA: recuerda lo
  último que se dijeron y contesta en su turno.
- Si no, usa a Jarvis v0, que solo CONTINÚA tu texto con lo que leyó.

Comandos:  /temp 0.5  (más serio)  ·  /temp 1.2  (más creativo)
           /nuevo  (olvida la plática)  ·  salir
"""
import os

from gpt import GPT
from tokenizador import Tokenizador

CARPETA = os.environ.get("JARVIS_CARPETA", "jarvis")


def main():
    tok = Tokenizador.cargar(os.path.join(CARPETA, "tokenizador.json"))
    ruta_platica = os.path.join(CARPETA, "jarvis_platica.npz")
    platica = os.path.exists(ruta_platica)
    modelo = GPT.cargar(ruta_platica if platica
                        else os.path.join(CARPETA, "jarvis_v0.npz"))
    print(f"Jarvis {'platicador' if platica else 'v0 (solo continúa texto)'}"
          f" listo ({modelo.cuantos_parametros():,} parámetros).")
    saltos = {i for i, p in enumerate(tok.vocabulario) if "\n" in p}
    temperatura = 0.7
    historia = ""
    while True:
        texto = input("\nTú: ").strip()
        if texto.lower() == "salir":
            break
        if texto.startswith("/temp "):
            temperatura = float(texto.split()[1])
            print(f"(temperatura = {temperatura})")
            continue
        if texto == "/nuevo":
            historia = ""
            print("(plática olvidada)")
            continue
        if not platica:
            ids = modelo.generar(tok.codificar(texto), cuantos=80,
                                 temperatura=temperatura)
            print("Jarvis:", tok.decodificar(ids))
            continue
        historia += f"Tú: {texto}\nJarvis:"
        inicio = tok.codificar(historia)
        # Solo cabe lo último que se dijeron (su "memoria" es el contexto).
        inicio = inicio[-(modelo.config["contexto"] - 60):]
        ids = modelo.generar(inicio, cuantos=60, temperatura=temperatura,
                             parar_en=saltos)
        respuesta = tok.decodificar(ids[len(inicio):]).strip()
        print("Jarvis:", respuesta)
        historia += f" {respuesta}\n"


if __name__ == "__main__":
    main()