"""Mileen 1.1: hacer crecer a Jarvis SIN que olvide lo que ya sabe.

Idea:
  - Las capas que ya tenía se copian tal cual.
  - Las capas nuevas nacen "calladas": su salida es 0. Como cada capa le SUMA
    algo a lo que ya pensó Jarvis (x = x + capa(x)), sumar 0 no cambia nada.
    Justo después de crecer, Jarvis contesta exactamente igual que antes.
  - Al seguir entrenando, las capas nuevas empiezan a aportar poco a poco.
  - Contexto: las posiciones que ya conocía se quedan; solo aprende las nuevas.

Qué puede crecer hoy:
  ✅ capas     (piensa más profundo)
  ✅ contexto  (recuerda más texto hacia atrás)
  ⏳ d         (el ancho de cada concepto): más adelante, con Net2Net.

Uso en Colab (después de montar tu Drive y poner JARVIS_CARPETA):
    !python crecer.py --capas 8 --contexto 256

Siempre deja un respaldo antes de crecer: respaldo_<capas>capas.npz
"""
import argparse
import os
import shutil

from gpt import GPT
from tensor import xp


def crecer(modelo, capas_nuevas=0, contexto_nuevo=None):
    """Regresa un GPT más grande que sabe lo mismo que `modelo`."""
    viejo = modelo.config
    nuevo = dict(viejo)
    nuevo["capas"] = viejo["capas"] + capas_nuevas
    nuevo["contexto"] = max(contexto_nuevo or 0, viejo["contexto"])
    grande = GPT(**nuevo)

    # 1. Vocabulario, norma final y salida: se copian tal cual.
    grande.tokens.datos = modelo.tokens.datos.copy()
    for a, b in zip(grande.norma.parametros() + grande.cabeza.parametros(),
                    modelo.norma.parametros() + modelo.cabeza.parametros()):
        a.datos = b.datos.copy()

    # 2. Posiciones: las que ya conocía se copian; las nuevas son nuevas.
    t = viejo["contexto"]
    grande.posiciones.datos[:t] = modelo.posiciones.datos

    # 3. Capas viejas se copian. Capas nuevas nacen calladas (salida en 0).
    for i, bloque in enumerate(grande.bloques):
        if i < len(modelo.bloques):
            for a, b in zip(bloque.parametros(),
                            modelo.bloques[i].parametros()):
                a.datos = b.datos.copy()
        else:
            for p in bloque.atencion.salida.parametros() + \
                    bloque.mlp2.parametros():
                p.datos = xp.zeros_like(p.datos)
    return grande


def crecer_guardado(ruta, capas_meta, contexto_meta=None):
    """Carga a Jarvis de `ruta`, lo hace crecer, respalda y guarda."""
    jarvis = GPT.cargar(ruta)
    c = jarvis.config
    print(f"Antes:  {c['capas']} capas, contexto {c['contexto']}, "
          f"{jarvis.cuantos_parametros():,} parámetros")
    contexto_meta = contexto_meta or c["contexto"]
    if c["capas"] >= capas_meta and c["contexto"] >= contexto_meta:
        print("✅ Jarvis ya tiene ese tamaño, no hago nada")
        return jarvis
    carpeta = os.path.dirname(ruta) or "."
    respaldo = os.path.join(carpeta, f"respaldo_{c['capas']}capas.npz")
    shutil.copy(ruta, respaldo)
    print(f"💾 Respaldo en {respaldo}")
    jarvis = crecer(jarvis, max(0, capas_meta - c["capas"]), contexto_meta)
    temporal = ruta.replace(".npz", ".tmp.npz")
    jarvis.guardar(temporal)
    os.replace(temporal, ruta)
    c = jarvis.config
    print(f"🌱 Ahora: {c['capas']} capas, contexto {c['contexto']}, "
          f"{jarvis.cuantos_parametros():,} parámetros")
    return jarvis


if __name__ == "__main__":
    carpeta = os.environ.get("JARVIS_CARPETA", "jarvis")
    p = argparse.ArgumentParser(description="Hacer crecer a Jarvis")
    p.add_argument("--capas", type=int, required=True,
                   help="cuántas capas quieres que tenga en total")
    p.add_argument("--contexto", type=int, default=None,
                   help="cuántos tokens recuerda hacia atrás")
    p.add_argument("--ruta", default=os.path.join(carpeta, "jarvis_v0.npz"))
    a = p.parse_args()
    crecer_guardado(a.ruta, a.capas, a.contexto)
