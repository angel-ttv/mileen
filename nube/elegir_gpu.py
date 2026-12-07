"""El vigilante elige la GPU que da MÁS APRENDIZAJE POR CADA PESO.

Idea (consejo de Tech Cancún IA): en vez de turnar A100 / H100 a ciegas,
medir cuántos tokens por segundo saca cada una con el Jarvis de hoy y
quedarse con la que da más tokens por peso.

Cómo:
  1. Cada vez que corre, lee jarvis/ficha.json (lo escribe el entrenamiento)
     y anota la velocidad de esa GPU para ese tamaño de Jarvis en
     /opt/charla/velocidades.json.
  2. Si todavía no midió a alguna de las GPUs con este tamaño de Jarvis,
     no elige (el vigilante sigue turnando para medirlas).
  3. Con todas medidas, imprime el tipo de máquina con más tokens por peso,
     usando los precios de gs://CUBETA/PRECIOS (pesos por hora), ej.:
        echo "a2-highgpu-1g 30 a3-highgpu-1g 50" | gcloud storage cp - gs://CUBETA/PRECIOS

Uso (lo llama vigilante.sh):
    python3 elegir_gpu.py ficha.json "a2-highgpu-1g a3-highgpu-1g" "<precios>"
Imprime el tipo elegido, o nada si todavía no puede elegir.
"""
import json
import os
import sys

VELOCIDADES = os.environ.get("JARVIS_VELOCIDADES",
                             "/opt/charla/velocidades.json")
# Nombre de la GPU (como lo dice PyTorch) -> tipo de máquina de Google.
TIPOS = {"A100": "a2-highgpu-1g", "H100": "a3-highgpu-1g",
         "L4": "g2-standard-8"}


def leer(ruta, defecto):
    try:
        with open(ruta) as f:
            return json.load(f)
    except (OSError, ValueError):
        return defecto


def anotar_velocidad(ficha, velocidades):
    gpu, tamano = ficha.get("gpu", ""), ficha.get("parametros")
    tok_s = ficha.get("tokens_seg")
    tipo = next((t for nombre, t in TIPOS.items() if nombre in gpu), None)
    if not (tipo and tamano and tok_s):
        return
    clave = f"{tipo}@{tamano}"
    # Se queda con la mejor medida (la primera ronda incluye compilar).
    velocidades[clave] = max(velocidades.get(clave, 0), int(tok_s))


def elegir(tipos, precios, velocidades, tamano):
    mejor, mejor_valor = None, 0.0
    for tipo in tipos:
        tok_s = velocidades.get(f"{tipo}@{tamano}")
        precio = precios.get(tipo)
        if not tok_s or not precio:
            return None          # falta medir o falta su precio: no elige
        valor = tok_s * 3600 / precio      # tokens por peso
        if valor > mejor_valor:
            mejor, mejor_valor = tipo, valor
    return mejor


def main():
    ruta_ficha, tipos, texto_precios = sys.argv[1], sys.argv[2].split(), \
        sys.argv[3] if len(sys.argv) > 3 else ""
    partes = texto_precios.split()
    precios = {partes[i]: float(partes[i + 1])
               for i in range(0, len(partes) - 1, 2)}
    ficha = leer(ruta_ficha, {})
    velocidades = leer(VELOCIDADES, {})
    anotar_velocidad(ficha, velocidades)
    try:
        with open(VELOCIDADES, "w") as f:
            json.dump(velocidades, f)
    except OSError:
        pass
    elegido = elegir(tipos, precios, velocidades, ficha.get("parametros"))
    if elegido:
        print(elegido)


if __name__ == "__main__":
    main()
