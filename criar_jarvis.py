"""Mileen: criar a Jarvis como a un bebé.

Le platicas, le cuentas cosas y lo corriges. Jarvis aprende un poquito
DESPUÉS DE CADA MENSAJE (no hay que esperar a otra sesión de entrenamiento).

En Colab (con GPU):
    from google.colab import drive; drive.mount('/content/drive')
    %env JARVIS_CARPETA=/content/drive/MyDrive/jarvis
    !python criar_jarvis.py

Cómo se usa:
    Escribe normal                → Jarvis contesta y aprende de la plática.
    /bien                         → lo premias: repasa su última respuesta.
    /asi  <lo que debió decir>    → lo corriges: aprende la respuesta buena.
    /cuento  <algo que le cuentas> → le cuentas algo (no contesta, solo lo
                                     aprende y lo repasa).
    /nuevo                        → empieza otra plática.
    salir                         → guarda todo y termina.

Seguridad:
  - Este Jarvis "bebé" se guarda aparte: jarvis_bebe.npz. Tu Jarvis grande
    (jarvis_v0.npz) NO se toca. Si el bebé sale mal, borras jarvis_bebe.npz.
  - Todo lo que le dices se anota en:
        jarvis/platicas/criando.txt   (para ajustar_jarvis.py)
        jarvis/mis_textos/criando.txt (entrenar_jarvis.py lo lee 3 veces más)
    Así, lo que le enseñes aquí también le llega al Jarvis grande cuando
    vuelvas a entrenar.

Ojo (honesto): un bebé de verdad aprende algo que le dices una vez. Jarvis
no: necesita que se lo repitas varias veces y en varias pláticas. Usa /bien
y /asi seguido, que es lo que más le enseña.
"""
import os
import time

from ajustar_jarvis import platicas_con_pesos
from gpt import GPT, AdamW, entrenar
from tensor import EN_GPU
from tokenizador import Tokenizador

CARPETA = os.environ.get("JARVIS_CARPETA", "jarvis")
TASA = 2e-5          # chiquita: aprende poquito cada vez y no se descompone
PASOS_POR_MENSAJE = 4
PASOS_PREMIO = 12    # /bien y /asi repasan más
LOTE = 4             # cabe en la L4 junto con lo demás


def anotar(ruta, texto):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "a", encoding="utf-8") as f:
        f.write(texto)


def repasar(modelo, tok, optim, texto, pasos):
    """Entrena unos pasos sobre `texto`. Si es corto, lo repite hasta que
    alcance para un pedazo del tamaño del contexto.
    Mileen 2.3: en una plática solo cuentan las respuestas de Jarvis; si es
    algo que le cuentas (/cuento), cuenta todo."""
    lineas = texto.split("\n")
    if any(l.startswith("Jarvis:") for l in lineas):
        ids, pesos = platicas_con_pesos(tok, [texto])
    else:
        ids = tok.codificar(texto + "\n\n")
        pesos = [1.0] * len(ids)
    t = modelo.config["contexto"]
    if not ids or not any(pesos):
        return
    veces = (t + 2) // len(ids) + 1
    entrenar(modelo, ids * veces, pasos=pasos, lote=LOTE, tasa=TASA,
             avisar=None, semilla=int(time.time()), optim=optim,
             pesos=pesos * veces)


# Hasta cuántas piezas contesta (para de todos modos al terminar su turno).
MAX_PIEZAS = int(os.environ.get("JARVIS_MAX_PIEZAS", 160))


def responder(modelo, tok, historia, saltos, temperatura):
    inicio = tok.codificar(historia + "Jarvis:")
    # Solo cabe lo último de la plática (su memoria es el contexto) y hay
    # que dejarle espacio para contestar.
    t = modelo.config["contexto"]
    largo = min(MAX_PIEZAS, t // 2)
    inicio = inicio[-max(t - largo, t // 2):]
    ids = modelo.generar(inicio, cuantos=largo, temperatura=temperatura,
                         parar_en=saltos, castigo=1.3, sin_repetir=3)
    return tok.decodificar(ids[len(inicio):]).strip()


def main():
    print("Calculadora:", "GPU (CuPy) 🚀" if EN_GPU else "CPU (NumPy) 🐢")
    tok = Tokenizador.cargar(os.path.join(CARPETA, "tokenizador.json"))
    ruta_bebe = os.path.join(CARPETA, "jarvis_bebe.npz")
    for ruta in (ruta_bebe, os.path.join(CARPETA, "jarvis_platica.npz"),
                 os.path.join(CARPETA, "jarvis_v0.npz")):
        if os.path.exists(ruta):
            modelo = GPT.cargar(ruta)
            print(f"👶 Cargué {os.path.basename(ruta)} "
                  f"({modelo.cuantos_parametros():,} parámetros)")
            break
    else:
        raise SystemExit(f"No encontré a Jarvis en {CARPETA}/")

    optim = AdamW(modelo.parametros(), tasa=TASA)
    saltos = {i for i, p in enumerate(tok.vocabulario) if "\n" in p}
    platicas = os.path.join(CARPETA, "platicas", "criando.txt")
    mis_textos = os.path.join(CARPETA, "mis_textos", "criando.txt")
    historia, ultima = "", ""
    temperatura = 0.7
    cambios = 0
    print("Háblale. Comandos: /bien  /asi ...  /cuento ...  /nuevo  salir\n")

    while True:
        texto = input("Tú: ").strip()
        if not texto:
            continue
        if texto.lower() == "salir":
            break

        if texto == "/nuevo":
            if historia:
                anotar(platicas, historia + "\n")
            historia, ultima = "", ""
            print("(nueva plática)\n")
            continue

        if texto == "/bien":
            if not ultima:
                print("(todavía no ha dicho nada)\n")
                continue
            repasar(modelo, tok, optim, ultima, PASOS_PREMIO)
            anotar(mis_textos, ultima + "\n\n")
            cambios += 1
            print("⭐ Premiado: va a repetir más eso.\n")
            continue

        if texto.startswith("/asi "):
            correcta = texto[5:].strip()
            pregunta = ultima.split("\nJarvis:")[0] if ultima else ""
            leccion = f"{pregunta}\nJarvis: {correcta}"
            # Cambia la respuesta mala por la buena en la plática.
            if ultima:
                historia = historia[: len(historia) - len(ultima) - 1]
            historia += leccion + "\n"
            repasar(modelo, tok, optim, leccion, PASOS_PREMIO)
            anotar(mis_textos, leccion + "\n\n")
            ultima = leccion
            cambios += 1
            print("✏️ Corregido: aprendió la respuesta buena.\n")
            continue

        if texto.startswith("/cuento "):
            cosa = texto[8:].strip()
            repasar(modelo, tok, optim, cosa, PASOS_PREMIO)
            anotar(mis_textos, cosa + "\n\n")
            cambios += 1
            print("📖 Se lo contaste: lo está repasando.\n")
            continue

        # Plática normal.
        historia += f"Tú: {texto}\n"
        respuesta = responder(modelo, tok, historia, saltos, temperatura)
        print(f"Jarvis: {respuesta}\n")
        ultima = f"Tú: {texto}\nJarvis: {respuesta}"
        historia += f"Jarvis: {respuesta}\n"
        repasar(modelo, tok, optim, historia, PASOS_POR_MENSAJE)
        cambios += 1

        if cambios % 10 == 0:   # guarda cada 10 mensajes por si se corta
            modelo.guardar(ruta_bebe)

    if historia:
        anotar(platicas, historia + "\n")
    temporal = ruta_bebe.replace(".npz", ".tmp.npz")
    modelo.guardar(temporal)
    os.replace(temporal, ruta_bebe)
    print(f"💾 Guardado en {ruta_bebe}. ¡Hasta luego!")


if __name__ == "__main__":
    main()
