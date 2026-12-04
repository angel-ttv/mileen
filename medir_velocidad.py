"""Mileen 1.7: ¿qué tan rápido aprende Jarvis y cuánto falta para GPT-2?

En Colab (con GPU, de preferencia la A100):
    !python medir_velocidad.py                 (forma GPT-2: 12 capas, 768)
    !python medir_velocidad.py --forma actual  (el Jarvis que ya tienes)
    !python medir_velocidad.py --forma chico   (para probar sin GPU)

Para medir cuánto tarda en responder, con 64 tokens de entrada y 32 de salida:
    python medir_velocidad.py --forma medio --generar 32 --prompt 64

Qué hace el modo de entrenamiento (no guarda ni cambia a Jarvis):
  1. Arma un Jarvis de prueba con esa forma (pesos al azar: aquí no importa
     lo que sepa, solo qué tan rápido hace las cuentas).
  2. Busca el lote más grande que cabe en la memoria de la GPU.
  3. Entrena unos pasos y mide cuántos tokens por segundo aprende.
  4. Calcula cuántas horas de GPU faltan para llegar a nivel GPT-2.

Cómo se mide el "nivel GPT-2" (aproximado, para planear):
  - Mínimo bueno ("Chinchilla"): leer ~20 tokens por cada parámetro.
  - Como GPT-2 de verdad: las réplicas modernas de GPT-2 chico (124M)
    leen ~10 mil millones de tokens.
  Un token de tu tokenizador es ~3-4 letras, así que 10 mil millones de
  tokens son unos 30-40 GB de texto.
"""
import argparse
import json
import os
import time

import numpy as np

from gpt import GPT, AdamW
from tensor import EN_GPU, a_cpu, xp

FORMAS = {
    "gpt2":  dict(contexto=1024, d=768, capas=12, cabezas=12),
    "medio": dict(contexto=512, d=512, capas=8, cabezas=8),
    "chico": dict(contexto=64, d=96, capas=2, cabezas=4),
}
# Lo máximo que hace la A100 en cuentas de 32 bits con TF32 (lo que usa
# Mileen): 156 billones de operaciones por segundo. Ninguna librería llega
# al 100%; PyTorch bien afinado anda en 40-50%.
PICO_A100 = 156e12


def vocabulario_de_jarvis(carpeta):
    ruta = os.path.join(carpeta, "tokenizador.json")
    if os.path.exists(ruta):
        with open(ruta, encoding="utf-8") as f:
            datos = json.load(f)
        voc = datos.get("vocabulario") if isinstance(datos, dict) else None
        if voc:
            return len(voc)
    return 2000   # el TAMANO_VOCAB de entrenar_jarvis.py


def forma_actual(carpeta):
    ruta = os.path.join(carpeta, "jarvis_v0.npz")
    if not os.path.exists(ruta):
        raise SystemExit(f"No encontré a Jarvis en {ruta}. Pon JARVIS_CARPETA "
                         "o usa --forma gpt2")
    config = json.loads(str(np.load(ruta)["config"]))
    config.pop("vocabulario", None)
    config.pop("semilla", None)
    return config


def liberar():
    if EN_GPU:
        xp.get_default_memory_pool().free_all_blocks()


def un_paso(modelo, optim, lote, azar, acumular=1):
    t = modelo.config["contexto"]
    v = modelo.config["vocabulario"]
    optim.limpiar()
    total = 0.0
    for _ in range(acumular):
        x = azar.integers(0, v, size=(lote, t))
        y = azar.integers(0, v, size=(lote, t))
        perdida = modelo.perdida(x, y)
        if acumular == 1:
            perdida.backward()
        else:
            (perdida * (1.0 / acumular)).backward()
        total = total + perdida.datos
    optim.paso()               # aquí la GPU termina sus cuentas (espera)
    return float(a_cpu(total)) / acumular


def lote_que_cabe(modelo, optim, azar, maximo=64, acumular=1):
    """Prueba lotes de grande a chico hasta que uno quepa en la memoria."""
    lote = maximo
    while lote >= 1:
        try:
            un_paso(modelo, optim, lote, azar, acumular)
            un_paso(modelo, optim, lote, azar, acumular)   # el 2o confirma que cabe
            return lote
        except Exception as e:  # noqa: BLE001 - "OutOfMemory" de CuPy
            sin_memoria = (isinstance(e, MemoryError)
                           or "memory" in str(e).lower())
            if not sin_memoria:
                raise
            print(f"   lote {lote}: no cabe en la memoria")
            liberar()
            lote //= 2
    raise SystemExit("Ni el lote 1 cabe: usa una forma más chica")


def horas(tokens, por_segundo):
    return tokens / por_segundo / 3600


def cuantos(tokens):
    if tokens >= 1e9:
        return f"{tokens / 1e9:.1f} mil millones"
    return f"{tokens / 1e6:.0f} millones"


def main():
    p = argparse.ArgumentParser(description="Medir la velocidad de Mileen")
    p.add_argument("--forma", default="gpt2",
                   choices=list(FORMAS) + ["actual"])
    p.add_argument("--segundos", type=float, default=120,
                   help="cuánto tiempo medir (más = más exacto)")
    p.add_argument("--lote", type=int, default=None,
                   help="fijar el lote en vez de buscar el más grande")
    p.add_argument("--acumular", type=int, default=1,
                   help="microlotes por actualización de pesos (como JARVIS_ACUMULAR)")
    p.add_argument("--generar", type=int, metavar="TOKENS",
                   help="medir generación en vez de entrenamiento")
    p.add_argument("--prompt", type=int, default=16, metavar="TOKENS",
                   help="largo del texto inicial para --generar")
    a = p.parse_args()
    if a.generar is not None and (a.generar < 1 or a.prompt < 1):
        p.error("--generar y --prompt deben ser positivos")
    acumular = a.acumular
    if acumular < 1:
        p.error("--acumular debe ser positivo")

    carpeta = os.environ.get("JARVIS_CARPETA", "jarvis")
    config = forma_actual(carpeta) if a.forma == "actual" else FORMAS[a.forma]
    vocab = vocabulario_de_jarvis(carpeta)
    modelo = GPT(vocabulario=vocab, **config)
    n = modelo.cuantos_parametros()
    t = config["contexto"]
    print(f"🧠 Forma '{a.forma}': {config['capas']} capas, ancho {config['d']}, "
          f"{config['cabezas']} cabezas, contexto {t}, vocabulario {vocab}")
    print(f"   {n:,} parámetros · "
          f"{'GPU ' + gpu_nombre() if EN_GPU else 'SIN GPU (solo para probar)'}")

    if a.generar is not None:
        azar = np.random.default_rng(0)
        inicio = azar.integers(vocab, size=a.prompt).tolist()
        modelo.generar(inicio, cuantos=1, azar=azar)
        tiempos = []
        for _ in range(3):
            azar = np.random.default_rng(1)
            inicio_reloj = time.perf_counter()
            modelo.generar(inicio, cuantos=a.generar, azar=azar)
            tiempos.append(time.perf_counter() - inicio_reloj)
        duracion = float(np.median(tiempos))
        print(f"   Prompt: {a.prompt} tokens · salida: {a.generar} tokens")
        print(f"   Mediana de 3 corridas: {duracion:.4f} s · "
              f"{a.generar / duracion:.2f} tokens/s")
        return

    optim = AdamW(modelo.parametros())
    azar = np.random.default_rng(0)
    if a.lote:
        lote = a.lote
        un_paso(modelo, optim, lote, azar, acumular)
    else:
        print("🔍 Buscando el lote más grande que cabe...")
        lote = lote_que_cabe(modelo, optim, azar, acumular=acumular)
    tokens_paso = lote * t * acumular
    print(f"   lote {lote} × {acumular} ({tokens_paso:,} tokens por paso)")

    print(f"⏱️  Midiendo {a.segundos:.0f} segundos...")
    pasos, inicio = 0, time.time()
    while time.time() - inicio < a.segundos or pasos < 3:
        un_paso(modelo, optim, lote, azar, acumular)
        pasos += 1
    duracion = time.time() - inicio
    por_segundo = pasos * tokens_paso / duracion
    print(f"   {pasos} pasos en {duracion:.0f} s · "
          f"{duracion / pasos:.2f} s por paso")

    # Operaciones por token: ~6 por parámetro (ida + regreso) + la atención.
    ops_token = 6 * n + 12 * config["capas"] * config["d"] * t
    uso = por_segundo * ops_token / PICO_A100
    memoria = ""
    if EN_GPU:
        usada = xp.get_default_memory_pool().total_bytes() / 1e9
        memoria = f" · memoria usada {usada:.1f} GB"

    chinchilla = 20 * n
    gpt2 = 10e9
    print("\n================= RESULTADO =================")
    print(f"⚡ {por_segundo:,.0f} tokens por segundo{memoria}")
    if EN_GPU:
        print(f"   Mileen usa ~{uso:.0%} de lo máximo de una A100 "
              "(PyTorch bien afinado: 40-50%)")
    print(f"\n📚 Para llegar a nivel GPT-2 con {n / 1e6:.0f}M parámetros:")
    for nombre, tokens in (("Mínimo bueno (Chinchilla)", chinchilla),
                           ("Como GPT-2 de verdad", gpt2)):
        h = horas(tokens, por_segundo)
        print(f"   {nombre}: {cuantos(tokens)} de tokens "
              f"(~{tokens * 3.5 / 1e9:.1f} GB de texto)")
        print(f"      -> {h:,.1f} horas de GPU (~{h / 24:,.1f} días seguidos)")
    print("=============================================")
    if not EN_GPU:
        print("ℹ️  Sin GPU los números no sirven para planear: córrelo en "
              "Colab con la A100.")


def gpu_nombre():
    try:
        props = xp.cuda.runtime.getDeviceProperties(0)
        nombre = props["name"]
        return nombre.decode() if isinstance(nombre, bytes) else str(nombre)
    except Exception:  # noqa: BLE001
        return ""


if __name__ == "__main__":
    main()
