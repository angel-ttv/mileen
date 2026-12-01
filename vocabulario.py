"""Mileen 1.2: agregarle letras y números nuevos al vocabulario de Jarvis
SIN que olvide nada.

El problema: el vocabulario de Jarvis salió del Quijote, que casi no trae
números ni letras raras. Todo lo que no conoce lo cambia por <?> (el token 0).
Por eso escribe cosas como "1<?>70".

El truco para no olvidar:
  - Hasta hoy, cada letra desconocida ERA un <?>. Jarvis ya aprendió qué
    hacer con un <?>.
  - Cada letra nueva nace como una COPIA del <?>: entra igual (misma fila de
    tokens) y sale igual (misma columna de la cabeza).
  - A la salida, la probabilidad que antes tenía <?> se reparte en partes
    iguales entre <?> y las letras nuevas (por eso se le resta log(n+1)).
    La suma da lo mismo que antes, así que Jarvis predice exactamente igual
    todo lo demás. Luego, entrenando, aprende a distinguir un 7 de un 9.

Uso en Colab (después de montar tu Drive y poner JARVIS_CARPETA):
    !python vocabulario.py
Lee los .txt de jarvis/libros/, busca letras que salgan seguido y que Jarvis
no conozca, y se las agrega. Antes deja respaldos.
"""
import argparse
import glob
import math
import os
import shutil
from collections import Counter

from gpt import GPT
from tokenizador import DESCONOCIDO, Tokenizador

MINIMO = 1000   # una letra debe salir al menos tantas veces para agregarse


def letras_nuevas(tok, textos, minimo=MINIMO):
    """Letras que salen al menos `minimo` veces y Jarvis no conoce."""
    cuenta = Counter()
    for texto in textos:
        cuenta.update(texto)
    conocidas = set(tok.ids)
    nuevas = [(letra, veces) for letra, veces in cuenta.most_common()
              if veces >= minimo and letra not in conocidas]
    return [letra for letra, _ in nuevas], cuenta


def ampliar_tokenizador(tok, nuevas):
    tok.vocabulario = list(tok.vocabulario) + list(nuevas)
    tok.ids = {pieza: i for i, pieza in enumerate(tok.vocabulario)}
    tok._memoria = None   # olvidar los cortes viejos: ya hay letras nuevas
    return tok


def ampliar_modelo(modelo, cuantas):
    """Regresa un GPT con `cuantas` tokens más, que predice igual que antes."""
    if cuantas == 0:
        return modelo
    config = dict(modelo.config)
    config["vocabulario"] += cuantas
    grande = GPT(**config)
    v = modelo.config["vocabulario"]
    # Todo lo demás se copia tal cual.
    for a, b in zip(grande.parametros(), modelo.parametros()):
        if a.datos.shape == b.datos.shape:
            a.datos = b.datos.copy()
    # Entrada: las filas viejas se copian; las nuevas son copia del <?>.
    grande.tokens.datos[:v] = modelo.tokens.datos
    grande.tokens.datos[v:] = modelo.tokens.datos[0]
    # Salida: columnas nuevas = copia de la del <?>, y la probabilidad del
    # <?> se reparte entre todos (restar log(n+1) a cada uno).
    w, b = modelo.cabeza.w.datos, modelo.cabeza.b.datos
    grande.cabeza.w.datos[:, :v] = w
    grande.cabeza.w.datos[:, v:] = w[:, :1]
    reparto = math.log(cuantas + 1)
    grande.cabeza.b.datos[:v] = b
    grande.cabeza.b.datos[v:] = b[0] - reparto
    grande.cabeza.b.datos[0] = b[0] - reparto
    return grande


def guardar_seguro(modelo, ruta):
    temporal = ruta.replace(".npz", ".tmp.npz")
    modelo.guardar(temporal)
    os.replace(temporal, ruta)


def main(carpeta, minimo):
    ruta_tok = os.path.join(carpeta, "tokenizador.json")
    tok = Tokenizador.cargar(ruta_tok)
    archivos = sorted(glob.glob(os.path.join(carpeta, "libros", "*.txt")))
    archivos += sorted(glob.glob(os.path.join(carpeta, "mis_textos", "*.txt")))
    if not archivos:
        raise SystemExit("No hay .txt en libros/ ni en mis_textos/")
    textos = (open(r, encoding="utf-8").read() for r in archivos)
    nuevas, cuenta = letras_nuevas(tok, textos, minimo)
    total = sum(cuenta.values())
    perdidas = sum(v for letra, v in cuenta.items() if letra not in tok.ids)
    print(f"Letras que hoy son <?>: {perdidas:,} de {total:,} "
          f"({100 * perdidas / total:.2f}%)")
    if not nuevas:
        print("✅ Jarvis ya conoce todas las letras comunes")
        return
    print(f"🔤 Agregando {len(nuevas)} letras: {''.join(nuevas)}")

    # Respaldos antes de tocar nada.
    v_viejo = len(tok.vocabulario)
    shutil.copy(ruta_tok, os.path.join(carpeta,
                                       f"respaldo_tokenizador_{v_viejo}.json"))
    ampliar_tokenizador(tok, nuevas)
    for nombre in ["jarvis_v0.npz", "jarvis_platica.npz"]:
        ruta = os.path.join(carpeta, nombre)
        if not os.path.exists(ruta):
            continue
        shutil.copy(ruta, ruta.replace(".npz", f"_respaldo_vocab{v_viejo}.npz"))
        modelo = GPT.cargar(ruta)
        guardar_seguro(ampliar_modelo(modelo, len(nuevas)), ruta)
        print(f"🧠 {nombre}: vocabulario {v_viejo} → {len(tok.vocabulario)}")
    tok.guardar(ruta_tok)
    quedan = sum(v for letra, v in cuenta.items() if letra not in tok.ids)
    print(f"✅ Ahora solo {100 * quedan / total:.3f}% de las letras son <?>")
    print("   La próxima vez que entrenes, los tokens se recalculan solos.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Agregar letras nuevas a Jarvis")
    p.add_argument("--minimo", type=int, default=MINIMO,
                   help="cuántas veces debe salir una letra para agregarla")
    a = p.parse_args()
    assert DESCONOCIDO  # el token 0 siempre es <?>
    main(os.environ.get("JARVIS_CARPETA", "jarvis"), a.minimo)
