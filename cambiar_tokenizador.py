"""Mileen 2.2: agrandar el tokenizador de Jarvis SIN empezar de cero.

Con 2,000 piezas, las palabras en español se parten en pedacitos y Jarvis
"ve" poco texto en su contexto. Aquí se agranda (por ejemplo a 16,000):

  1. EXTENDER el tokenizador: se quedan TODAS las piezas viejas con su mismo
     número, y se siguen aprendiendo uniones nuevas encima ("habl"+"aron"
     -> "hablaron"). Así cada pieza nueva está hecha de piezas viejas.
  2. CIRUGÍA en Jarvis: las capas de adentro (lo que sabe del idioma) se
     copian tal cual. Solo crecen las dos orillas:
       - la tabla de entrada (embeddings): el vector de una pieza nueva
         empieza como el PROMEDIO de los vectores de sus piezas viejas;
       - la capa de salida: igual, el promedio de sus columnas.
     Así Jarvis no arranca en blanco: al principio empeora un poco y se
     recupera mucho más rápido que si empezara de cero.
  3. RESPALDO: antes de cambiar nada, guarda lo viejo como
     respaldo_vocab<N>_*. Si sale mal, se regresa copiando esos archivos.

Uso (con JARVIS_CARPETA puesto):
    python cambiar_tokenizador.py --tamano 16000              (todo)
    python cambiar_tokenizador.py --tamano 16000 --solo-probar
        (no cambia nada: solo arma el nuevo aparte, *_nuevo.*)

En la máquina de la nube se pide así (ver nube/inicio.sh):
    gcloud storage cp /dev/null gs://TU_CUBETA/jarvis/CAMBIAR_TOKENIZADOR
y luego reiniciar la máquina.
"""
import argparse
import glob
import heapq
import json
import os
import shutil
import time
from collections import Counter, defaultdict

import numpy as np

from gpt import GPT
from tensor import TIPO, a_cpu, xp
from tokenizador import PEDAZOS, Tokenizador

CARPETA = os.environ.get("JARVIS_CARPETA", "jarvis")


# ------------------------------------------------------------ 1. extender
def leer_muestra(carpeta, mb):
    """Un pedazo de cada texto de jarvis/libros/ hasta juntar `mb` MB."""
    rutas = sorted(glob.glob(os.path.join(carpeta, "libros", "*.txt")))
    if not rutas:
        raise SystemExit(f"No hay textos en {carpeta}/libros/")
    por_archivo = int(mb * 1e6 / len(rutas))
    partes = []
    for ruta in rutas:
        with open(ruta, encoding="utf-8") as f:
            partes.append(f.read(por_archivo))
    return "\n\n".join(partes)


def extender(viejo, texto, tamano, min_veces=2):
    """Sigue aprendiendo uniones a partir del tokenizador viejo.

    Versión rápida de BPE: cuenta las parejas una vez y, en cada unión,
    solo actualiza las palabras que la contienen (no todas)."""
    t0 = time.time()
    pedazos = Counter(PEDAZOS.findall(texto))
    pedazos = {p: v for p, v in pedazos.items() if v >= min_veces}
    print(f"   {len(pedazos):,} palabras distintas en la muestra")
    palabras = [viejo.piezas(p) for p in pedazos]   # cortadas como antes
    veces = list(pedazos.values())

    parejas = Counter()
    donde = defaultdict(set)          # pareja -> palabras que la tienen
    for i, piezas in enumerate(palabras):
        for a, b in zip(piezas, piezas[1:]):
            parejas[(a, b)] += veces[i]
            donde[(a, b)].add(i)
    monton = [(-c, p) for p, c in parejas.items()]
    heapq.heapify(monton)

    nuevo = Tokenizador()
    nuevo.vocabulario = list(viejo.vocabulario)
    nuevo.uniones = list(viejo.uniones)
    conocidas = set(nuevo.vocabulario)

    while len(nuevo.vocabulario) < tamano and monton:
        c, pareja = heapq.heappop(monton)
        if -c != parejas.get(pareja, 0):
            continue                  # dato viejo del montón: se ignora
        if -c < min_veces:
            break
        a, b = pareja
        nueva = a + b
        nuevo.uniones.append(pareja)
        if nueva not in conocidas:
            nuevo.vocabulario.append(nueva)
            conocidas.add(nueva)
        cambiadas = Counter()
        for i in list(donde.pop(pareja, ())):
            antes = palabras[i]
            for x, y in zip(antes, antes[1:]):
                parejas[(x, y)] -= veces[i]
                cambiadas[(x, y)] += 0
            despues = Tokenizador._unir(antes, a, b)
            palabras[i] = despues
            for x, y in zip(despues, despues[1:]):
                parejas[(x, y)] += veces[i]
                donde[(x, y)].add(i)
                cambiadas[(x, y)] += 0
        parejas.pop(pareja, None)
        for p in cambiadas:
            if parejas.get(p, 0) > 0:
                heapq.heappush(monton, (-parejas[p], p))
            else:
                parejas.pop(p, None)
        n = len(nuevo.vocabulario)
        if n % 1000 == 0:
            print(f"   {n:,} piezas · {time.time() - t0:.0f} s", flush=True)
    nuevo.ids = {p: i for i, p in enumerate(nuevo.vocabulario)}
    return nuevo


# ------------------------------------------------------------ 2. cirugía
def cirugia(modelo, viejo, nuevo):
    """Jarvis con el vocabulario nuevo, sin perder lo que sabe."""
    v_viejo, v_nuevo = len(viejo.vocabulario), len(nuevo.vocabulario)
    config = dict(modelo.config, vocabulario=v_nuevo)
    otro = GPT(**config)
    for p_viejo, p_nuevo in zip(modelo.parametros(), otro.parametros()):
        if p_viejo.datos.shape == p_nuevo.datos.shape:
            p_nuevo.datos = p_viejo.datos.copy()

    tabla = a_cpu(modelo.tokens.datos)              # vocab × d
    w = a_cpu(modelo.cabeza.w.datos)                # d × vocab
    b = a_cpu(modelo.cabeza.b.datos)                # vocab
    tabla_n = np.zeros((v_nuevo, tabla.shape[1]), dtype=TIPO)
    w_n = np.zeros((w.shape[0], v_nuevo), dtype=TIPO)
    b_n = np.zeros(v_nuevo, dtype=TIPO)
    tabla_n[:v_viejo], w_n[:, :v_viejo], b_n[:v_viejo] = tabla, w, b
    for i in range(v_viejo, v_nuevo):
        partes = [viejo.ids.get(p, 0) for p in viejo.piezas(nuevo.vocabulario[i])]
        tabla_n[i] = tabla[partes].mean(axis=0)
        w_n[:, i] = w[:, partes].mean(axis=1)
        # Una palabra completa es menos probable que su primer pedazo.
        b_n[i] = b[partes].mean() - np.log(len(partes))
    otro.tokens.datos = xp.asarray(tabla_n)
    otro.cabeza.w.datos = xp.asarray(w_n)
    otro.cabeza.b.datos = xp.asarray(b_n)
    return otro


# ------------------------------------------------------------ 3. todo junto
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tamano", type=int, default=16000)
    p.add_argument("--muestra-mb", type=float, default=150,
                   help="MB de texto para aprender las piezas nuevas")
    p.add_argument("--solo-probar", action="store_true")
    a = p.parse_args()
    if a.tamano > 65535:
        raise SystemExit("Mileen guarda los tokens en 16 bits: máximo 65,535")

    ruta_tok = os.path.join(CARPETA, "tokenizador.json")
    ruta_mod = os.path.join(CARPETA, "jarvis_v0.npz")
    viejo = Tokenizador.cargar(ruta_tok)
    modelo = GPT.cargar(ruta_mod)
    v = len(viejo.vocabulario)
    if v >= a.tamano:
        print(f"El tokenizador ya tiene {v:,} piezas: no hay nada que hacer")
        return
    print(f"🔤 Tokenizador: {v:,} → {a.tamano:,} piezas")

    texto = leer_muestra(CARPETA, a.muestra_mb)
    print(f"   Muestra: {len(texto) / 1e6:.0f} millones de letras")
    nuevo = extender(viejo, texto, a.tamano)
    print(f"   Quedó con {len(nuevo.vocabulario):,} piezas")
    prueba = texto[:200_000]
    antes, despues = len(viejo.codificar(prueba)), len(nuevo.codificar(prueba))
    print(f"   El mismo texto: {antes:,} → {despues:,} tokens "
          f"({antes / despues:.2f} veces más corto)")

    print("🩺 Cirugía: copiando lo que sabe a la forma nueva")
    otro = cirugia(modelo, viejo, nuevo)
    print(f"   Jarvis: {modelo.cuantos_parametros():,} → "
          f"{otro.cuantos_parametros():,} parámetros")

    if a.solo_probar:
        nuevo.guardar(os.path.join(CARPETA, "tokenizador_nuevo.json"))
        otro.guardar(os.path.join(CARPETA, "jarvis_v0_nuevo.npz"))
        print("✅ Guardado aparte (*_nuevo.*). Tu Jarvis actual no cambió.")
        return

    for ruta in (ruta_tok, ruta_mod,
                 os.path.join(CARPETA, "optimizador_v0.npz")):
        if os.path.exists(ruta):
            shutil.copy2(ruta, os.path.join(
                CARPETA, f"respaldo_vocab{v}_{os.path.basename(ruta)}"))
    # El lector vuelve a contar desde aquí (el texto se mide distinto).
    for viejo_json in ("lector.json", "tokens_actuales.json"):
        ruta = os.path.join(CARPETA, viejo_json)
        if os.path.exists(ruta):
            os.remove(ruta)
    # El optimizador viejo ya no le queda (otras formas): uno nuevo.
    for opt in ("optimizador_v0.npz", "optimizador_pt.pt"):
        if os.path.exists(os.path.join(CARPETA, opt)):
            os.rename(os.path.join(CARPETA, opt),
                      os.path.join(CARPETA, opt + ".antes_de_tokenizador"))
    # Optimizador nuevo = calentar despacio (igual que al crecer).
    try:
        pasos = int(json.load(open(os.path.join(CARPETA, "progreso.json")))
                    ["pasos_hechos"])
    except (OSError, ValueError, KeyError):
        pasos = 0
    with open(os.path.join(CARPETA, "crecio.json"), "w") as f:
        json.dump({"paso": pasos}, f)
    temporal = ruta_mod.replace(".npz", ".tmp.npz")
    otro.guardar(temporal)
    nuevo.guardar(ruta_tok + ".tmp")
    os.replace(temporal, ruta_mod)
    os.replace(ruta_tok + ".tmp", ruta_tok)
    print(f"✅ Listo. Respaldo del viejo: respaldo_vocab{v}_*")
    print("   Al entrenar, los tokens se recalculan solos con el nuevo.")


if __name__ == "__main__":
    main()
