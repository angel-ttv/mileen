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
  ✅ d         (el ancho de cada concepto)   ← Mileen 1.6
     Solo a múltiplos: 256 -> 512 -> 768. Las cabezas crecen igual (cada
     cabeza sigue de 64), así que 768 queda con 12 cabezas como GPT-2.

Cómo crece a lo ancho sin olvidar (idea de "Net2Net"):
  - Cada concepto de Jarvis se COPIA: el vector [a, b, c] pasa a ser
    [a, b, c, a, b, c, a, b, c] (con 3 veces).
  - Cada peso se reparte entre las copias en partes que suman lo mismo,
    así que las cuentas dan EXACTAMENTE lo mismo que antes.
  - Ojo: si las partes fueran iguales (W/3 cada una), las copias aprenderían
    idéntico y nunca se volverían distintas (sería como no crecer). Por eso
    las partes se reparten al azar (ej. 50%, 20%, 30%): siguen sumando lo
    mismo, pero cada copia recibe derivadas distintas y se separa.

Uso en Colab (después de montar tu Drive y poner JARVIS_CARPETA):
    !python crecer.py --capas 8 --contexto 256
    !python crecer.py --ancho 768 --capas 12 --contexto 1024   (forma GPT-2)

Siempre deja un respaldo antes de crecer: respaldo_<capas>capas.npz
"""
import argparse
import os
import shutil

import numpy as np

from gpt import GPT
from tensor import xp


def ensanchar(modelo, veces, mezcla=0.5, semilla=0):
    """Regresa un GPT `veces` más ancho (d × veces) que sabe lo mismo.

    Regla para cada Lineal (entrada -> salida): el peso W se acomoda en una
    cuadrícula de veces × veces pedazos. La entrada es [x, x, x], así que
    cada salida suma x @ (pedazo1 + pedazo2 + pedazo3). Si los pedazos de
    cada columna suman W, da x @ W: igualito que antes.

    Los pedazos NO son iguales (W/3, W/3, W/3): se reparten al azar, por
    ejemplo 0.5·W, 0.2·W, 0.3·W. Siguen sumando W, pero como son distintos,
    las copias reciben derivadas distintas y aprenden cosas distintas.
    `mezcla`: qué tan desigual es el reparto (0 = partes iguales).
    """
    if veces == 1:
        return modelo
    viejo = modelo.config
    nuevo = dict(viejo, d=viejo["d"] * veces,
                 cabezas=viejo["cabezas"] * veces)
    ancho = GPT(**nuevo)
    azar = np.random.default_rng(semilla)

    def repartir(w, cuadricula):
        filas, columnas = cuadricula
        # partes[i] = cuánto le toca al pedazo i de cada número de W.
        # Se centran para que en cada columna sumen exactamente 1.
        ruido = azar.normal(0, mezcla / filas,
                            (filas, columnas) + w.shape).astype(np.float32)
        partes = 1.0 / filas + ruido - ruido.mean(axis=0, keepdims=True)
        partes = xp.asarray(partes)
        bloques = [[w * partes[i, j] for j in range(columnas)]
                   for i in range(filas)]
        return xp.concatenate([xp.concatenate(fila, axis=1)
                               for fila in bloques], axis=0)

    def copiar_lineal(nueva, vieja, cuadricula):
        nueva.w.datos = repartir(vieja.w.datos, cuadricula)
        nueva.b.datos = xp.tile(vieja.b.datos, cuadricula[1])

    def copiar_norma(nueva, vieja):
        # El promedio y la varianza de [x, x, x] son los mismos que de x,
        # así que LayerNorm da [norma(x), norma(x), norma(x)].
        nueva.gamma.datos = xp.tile(vieja.gamma.datos, veces)
        nueva.beta.datos = xp.tile(vieja.beta.datos, veces)

    cuadro = (veces, veces)
    ancho.tokens.datos = xp.tile(modelo.tokens.datos, (1, veces))
    ancho.posiciones.datos = xp.tile(modelo.posiciones.datos, (1, veces))
    for bn, bv in zip(ancho.bloques, modelo.bloques):
        copiar_norma(bn.n1, bv.n1)
        copiar_norma(bn.n2, bv.n2)
        for nombre in ("q", "k", "v", "salida"):
            copiar_lineal(getattr(bn.atencion, nombre),
                          getattr(bv.atencion, nombre), cuadro)
        copiar_lineal(bn.mlp1, bv.mlp1, cuadro)
        copiar_lineal(bn.mlp2, bv.mlp2, cuadro)
    copiar_norma(ancho.norma, modelo.norma)
    # La salida va de d a vocabulario: solo se reparte la entrada.
    copiar_lineal(ancho.cabeza, modelo.cabeza, (veces, 1))
    return ancho


def crecer(modelo, capas_nuevas=0, contexto_nuevo=None, ancho_nuevo=None):
    """Regresa un GPT más grande que sabe lo mismo que `modelo`."""
    d = modelo.config["d"]
    if ancho_nuevo and ancho_nuevo > d:
        if ancho_nuevo % d:
            raise ValueError(f"El ancho nuevo ({ancho_nuevo}) debe ser "
                             f"múltiplo del actual ({d}): ej. {d * 2}, "
                             f"{d * 3}")
        modelo = ensanchar(modelo, ancho_nuevo // d)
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


def _describir(c):
    return (f"{c['capas']} capas, ancho {c['d']}, {c['cabezas']} cabezas, "
            f"contexto {c['contexto']}")


def crecer_guardado(ruta, capas_meta=None, contexto_meta=None,
                    ancho_meta=None):
    """Carga a Jarvis de `ruta`, lo hace crecer, respalda y guarda."""
    jarvis = GPT.cargar(ruta)
    c = jarvis.config
    print(f"Antes:  {_describir(c)} · {jarvis.cuantos_parametros():,} "
          "parámetros")
    capas_meta = capas_meta or c["capas"]
    contexto_meta = contexto_meta or c["contexto"]
    ancho_meta = ancho_meta or c["d"]
    if (c["capas"] >= capas_meta and c["contexto"] >= contexto_meta
            and c["d"] >= ancho_meta):
        print("✅ Jarvis ya tiene ese tamaño, no hago nada")
        return jarvis
    carpeta = os.path.dirname(ruta) or "."
    respaldo = os.path.join(carpeta,
                            f"respaldo_{c['capas']}capas_{c['d']}d.npz")
    shutil.copy(ruta, respaldo)
    print(f"💾 Respaldo en {respaldo}")
    jarvis = crecer(jarvis, max(0, capas_meta - c["capas"]), contexto_meta,
                    ancho_meta)
    temporal = ruta.replace(".npz", ".tmp.npz")
    jarvis.guardar(temporal)
    os.replace(temporal, ruta)
    print(f"🌱 Ahora: {_describir(jarvis.config)} · "
          f"{jarvis.cuantos_parametros():,} parámetros")
    if ancho_meta > c["d"]:
        print("ℹ️  Al crecer a lo ancho, la memoria del optimizador ya no le "
              "queda: entrenar_jarvis.py empieza una nueva con subida suave.")
    return jarvis


if __name__ == "__main__":
    carpeta = os.environ.get("JARVIS_CARPETA", "jarvis")
    p = argparse.ArgumentParser(description="Hacer crecer a Jarvis")
    p.add_argument("--capas", type=int, default=None,
                   help="cuántas capas quieres que tenga en total")
    p.add_argument("--contexto", type=int, default=None,
                   help="cuántos tokens recuerda hacia atrás")
    p.add_argument("--ancho", type=int, default=None,
                   help="ancho (d) total; múltiplo del actual, ej. 512 o 768")
    p.add_argument("--ruta", default=os.path.join(carpeta, "jarvis_v0.npz"))
    a = p.parse_args()
    if not (a.capas or a.contexto or a.ancho):
        p.error("dime qué crecer: --capas, --contexto y/o --ancho")
    crecer_guardado(a.ruta, a.capas, a.contexto, a.ancho)
