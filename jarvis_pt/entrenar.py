"""Entrena a Jarvis con PyTorch (mismo Jarvis, mismos datos, más rápido).

Es el reemplazo de entrenar_jarvis.py en la GPU:
  - Usa los MISMOS textos y tokens (juntar_texto / tokens_con_memoria).
  - Carga jarvis_v0.npz y sigue desde el paso donde iba (progreso.json).
  - La memoria del optimizador se pasa de Mileen (optimizador_v0.npz) a
    PyTorch la primera vez; después se guarda en optimizador_pt.pt.
  - Cada ronda guarda jarvis_v0.npz en el formato de Mileen, así la página,
    ajustar_jarvis.py y todo lo demás lo siguen usando igual.

    JARVIS_CARPETA=/opt/jarvis/cerebro python jarvis_pt/entrenar.py

Mismos ajustes por variables: JARVIS_PASOS, JARVIS_LOTE, JARVIS_ACUMULAR,
JARVIS_TASA, JARVIS_META. Extra: JARVIS_COMPILAR=0 apaga torch.compile.
"""
import json
import math
import os
import sys
import time

# Las funciones de datos de Mileen se usan en CPU (NumPy): la GPU es de PyTorch.
os.environ["MILEEN_GPU"] = "0"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import entrenar_jarvis as ej  # noqa: E402
from gpt import tasa_coseno  # noqa: E402
from jarvis_pt.datos import tokens_y_letras  # noqa: E402
from jarvis_pt.modelo import JarvisGPT  # noqa: E402
from tokenizador import Tokenizador  # noqa: E402

CARPETA = ej.CARPETA_SALIDA
GPU = torch.cuda.is_available()
DISPOSITIVO = "cuda" if GPU else "cpu"
PASOS = int(os.environ.get("JARVIS_PASOS", 3000 if GPU else 30))
LOTE = int(os.environ.get("JARVIS_LOTE", 8 if GPU else 2))
ACUMULAR = int(os.environ.get("JARVIS_ACUMULAR", 4 if GPU else 1))
TASA = float(os.environ.get("JARVIS_TASA", 3e-4))
META = int(os.environ.get("JARVIS_META", 150_000))
# Segundo ciclo (para los 200 GB nuevos): al pasar META, la tasa vuelve a
# subir suave hasta CICLO_TASA y baja despacio hasta el mínimo en CICLO_META.
CICLO_TASA = float(os.environ.get("JARVIS_CICLO_TASA", 1.5e-4))
CICLO_META = int(os.environ.get("JARVIS_CICLO_META", 3_000_000))
CICLO_CALENTAR = int(os.environ.get("JARVIS_CICLO_CALENTAR", 1000))
COMPILAR = GPU and os.environ.get("JARVIS_COMPILAR", "1") == "1"
CALENTAR = ej.CALENTAR
# Después de crecer, el optimizador nace sin memoria: con 300 pasos de subida
# la pérdida brincó de 3.27 a 3.44 al pasar de 80 M a 335 M. Al crecer, la
# tasa sube mucho más despacio.
CALENTAR_CRECER = int(os.environ.get("JARVIS_CALENTAR_CRECER", 3000))
PRUEBA = ej.PRUEBA
INICIOS = ej.INICIOS


def lote_al_azar(tokens, t, lote, azar, hueco=None):
    """hueco=(inicio, largo): ese tramo (la validación) nunca se usa."""
    if hueco is None:
        inicios = azar.integers(0, len(tokens) - t - 1, size=lote)
    else:
        h0, largo = hueco
        salto = largo + t + 1          # ni un pedazo que toque la validación
        inicios = azar.integers(0, len(tokens) - t - 1 - salto, size=lote)
        inicios = np.where(inicios >= h0 - t - 1, inicios + salto, inicios)
    idx = inicios[:, None] + np.arange(t + 1)
    trozo = torch.from_numpy(tokens[idx].astype(np.int64))
    if GPU:
        trozo = trozo.pin_memory().to(DISPOSITIVO, non_blocking=True)
    return trozo[:, :-1], trozo[:, 1:]


def contexto_mixto():
    """bf16 en la GPU (la L4 lo hace rapidísimo y no se desborda como fp16)."""
    if GPU:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


@torch.no_grad()
def evaluar(modelo, tokens, lotes=20, lote=32, semilla=123):
    """Igual que gpt.evaluar de Mileen: siempre los mismos pedazos."""
    modelo.eval()
    t = modelo.config["contexto"]
    azar = np.random.default_rng(semilla)
    total = 0.0
    for _ in range(lotes):
        x, y = lote_al_azar(tokens, t, lote, azar)
        with contexto_mixto():
            _, perdida = modelo(x, y)
        total += float(perdida)
    modelo.train()
    return total / lotes


def buscar(tokens, pedazo):
    """Dónde empieza `pedazo` dentro de `tokens` (o None)."""
    lugares = np.flatnonzero(tokens[:len(tokens) - len(pedazo)] == pedazo[0])
    for k in range(1, len(pedazo)):
        if len(lugares) == 0:
            return None
        lugares = lugares[tokens[lugares + k] == pedazo[k]]
    return int(lugares[0]) if len(lugares) else None


def validacion_fija(tokens, piezas):
    """Siempre el MISMO texto de prueba, aunque el lector meta texto nuevo.

    La primera vez guarda el 0.5% final (lo que ya se usaba de prueba) en
    validacion.npy. Después lo busca dentro de los tokens y ese tramo nunca
    se usa para aprender. Regresa (tokens_prueba, (inicio, largo)).
    """
    ruta = os.path.join(CARPETA, "validacion.npy")
    ruta_info = os.path.join(CARPETA, "validacion.json")
    if os.path.exists(ruta) and os.path.exists(ruta_info):
        info = json.load(open(ruta_info))
        prueba = np.load(ruta)
        if info.get("piezas") == piezas:
            donde = buscar(tokens, prueba[:64])
            if donde is not None:
                print(f"🧪 Validación fija: {len(prueba):,} tokens "
                      f"(desde {info.get('desde', '?')})")
                return prueba, (donde, len(prueba))
            print("🧪 No encontré la validación en el texto: armo una nueva")
        else:
            print("🧪 Cambió el tokenizador: armo validación nueva "
                  "(el error de prueba no se compara con el de antes)")
    corte = int(len(tokens) * (1 - PRUEBA))
    prueba = np.array(tokens[corte:])
    np.save(ruta + ".tmp.npy", prueba)
    os.replace(ruta + ".tmp.npy", ruta)
    with open(ruta_info, "w") as f:
        json.dump({"piezas": piezas, "desde": time.strftime("%Y-%m-%d")}, f)
    print(f"🧪 Validación fija nueva: {len(prueba):,} tokens")
    return prueba, (corte, len(prueba))


def crear_optimizador(modelo, tasa=None):
    """AdamW como el de Mileen: decaimiento solo a matrices (2D o más)."""
    con = [p for p in modelo.parameters() if p.dim() >= 2]
    sin = [p for p in modelo.parameters() if p.dim() < 2]
    extra = {"fused": True} if GPU else {}
    return torch.optim.AdamW([{"params": con, "weight_decay": 0.1},
                              {"params": sin, "weight_decay": 0.0}],
                             lr=TASA if tasa is None else tasa, betas=(0.9, 0.95), eps=1e-8, **extra)


def optimizador_desde_mileen(modelo, optim, ruta):
    """Pasa m y v (la 'memoria del camino') de Mileen a PyTorch."""
    datos = np.load(ruta)
    pares = modelo.parametros_mileen()
    if any(f"m{i}" not in datos for i in range(len(pares))):
        return False
    paso = float(datos["paso_n"])
    for i, (p, trans) in enumerate(pares):
        m = torch.from_numpy(np.asarray(datos[f"m{i}"], dtype=np.float32))
        v = torch.from_numpy(np.asarray(datos[f"v{i}"], dtype=np.float32))
        if trans:
            m, v = m.T, v.T
        if m.shape != p.shape:
            return False
        # "step" en el mismo lugar que el peso (la GPU): AdamW fused lo exige.
        optim.state[p] = {"step": torch.tensor(paso, dtype=torch.float32,
                                               device=p.device),
                          "exp_avg": m.contiguous().to(p.device),
                          "exp_avg_sq": v.contiguous().to(p.device)}
    return True


def anotar_ficha(**datos):
    """ficha.json: los datos de Jarvis para el tablero (/admin). Se sube a la
    cubeta junto con el cerebro. Guarda los últimos errores de prueba."""
    ruta = os.path.join(CARPETA, "ficha.json")
    try:
        with open(ruta, encoding="utf-8") as f:
            ficha = json.load(f)
    except (OSError, ValueError):
        ficha = {}
    if "error_prueba" in datos:
        historia = ficha.get("historia_prueba", [])
        historia.append([datos["pasos"], round(datos["error_prueba"], 4),
                         int(time.time())])
        ficha["historia_prueba"] = historia[-200:]
    ficha.update(datos, fecha=int(time.time()))
    try:
        with open(ruta + ".tmp", "w", encoding="utf-8") as f:
            json.dump(ficha, f, ensure_ascii=False)
        os.replace(ruta + ".tmp", ruta)
    except OSError as e:
        print(f"(no pude escribir ficha.json: {e})")


def guardar(modelo, optim, hechos):
    """Cada archivo lleva el número de paso adentro: si la subida a la nube
    se corta a la mitad y quedan archivos de rondas distintas, al cargar se
    nota y no se mezclan. GUARDANDO le avisa al subidor que espere."""
    aviso = os.path.join(CARPETA, "GUARDANDO")
    open(aviso, "w").close()
    try:
        ruta_modelo = os.path.join(CARPETA, "jarvis_v0.npz")
        temporal = ruta_modelo.replace(".npz", ".tmp.npz")
        modelo.guardar_npz(temporal, pasos=hechos)
        os.replace(temporal, ruta_modelo)
        ruta_optim = os.path.join(CARPETA, "optimizador_pt.pt")
        torch.save({"pasos": hechos, "estado": optim.state_dict()},
                   ruta_optim + ".tmp")
        os.replace(ruta_optim + ".tmp", ruta_optim)
        with open(os.path.join(CARPETA, "progreso.json"), "w") as f:
            json.dump({"pasos_hechos": hechos}, f)
    finally:
        os.remove(aviso)


def _cubeta():
    """La cubeta de la máquina (del metadata de Google), o JARVIS_CUBETA."""
    if os.environ.get("JARVIS_CUBETA"):
        return os.environ["JARVIS_CUBETA"]
    import urllib.request
    try:
        pedido = urllib.request.Request(
            "http://metadata.google.internal/computeMetadata/v1/instance/"
            "attributes/cubeta", headers={"Metadata-Flavor": "Google"})
        return urllib.request.urlopen(pedido, timeout=3).read().decode().strip()
    except Exception:  # noqa: BLE001 - fuera de Google Cloud
        return ""


def _pasos_actuales():
    ruta = os.path.join(CARPETA, "progreso.json")
    try:
        return int(json.load(open(ruta))["pasos_hechos"])
    except (OSError, ValueError, KeyError):
        return 0


def crecer_si_lo_piden():
    """Orden de crecer: gs://CUBETA/jarvis/CRECER con, por ejemplo,
        --ancho 1024 --capas 24
    Crece sin olvidar (crecer.py), respalda el cerebro de antes, empieza un
    optimizador nuevo y borra la orden. También sirve un CRECER local en la
    carpeta (para probar sin la nube)."""
    import shlex
    import subprocess
    orden, cubeta = "", _cubeta()
    local = os.path.join(CARPETA, "CRECER")
    if os.path.exists(local):
        orden = open(local).read()
    elif cubeta:
        r = subprocess.run(["gcloud", "storage", "cat",
                            f"gs://{cubeta}/jarvis/CRECER"],
                           capture_output=True, text=True)
        orden = r.stdout if r.returncode == 0 else ""
    if not orden.strip():
        return
    meta = {"--capas": None, "--ancho": None, "--contexto": None}
    partes = shlex.split(orden)
    for i, p in enumerate(partes[:-1]):
        if p in meta:
            meta[p] = int(partes[i + 1])
    print(f"🌱 Orden de crecer: {orden.strip()}", flush=True)
    from crecer import crecer_guardado
    crecer_guardado(os.path.join(CARPETA, "jarvis_v0.npz"), meta["--capas"],
                    meta["--contexto"], meta["--ancho"])
    for viejo in ("optimizador_pt.pt", "optimizador_v0.npz"):
        ruta = os.path.join(CARPETA, viejo)
        if os.path.exists(ruta):
            os.replace(ruta, ruta + ".antes_de_crecer")
    if os.path.exists(local):
        os.remove(local)
    elif cubeta:
        subprocess.run(["gcloud", "storage", "mv", f"gs://{cubeta}/jarvis/CRECER",
                        f"gs://{cubeta}/CRECER_hecho"], capture_output=True)
    # Se anota en qué paso creció para calentar despacio (aunque la máquina
    # se apague a la mitad del calentamiento).
    with open(os.path.join(CARPETA, "crecio.json"), "w") as f:
        json.dump({"paso": _pasos_actuales()}, f)
    print("🌱 Listo: Jarvis creció sin olvidar. Sigo entrenando.", flush=True)


def main():
    crecer_si_lo_piden()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    nombre = torch.cuda.get_device_name(0) if GPU else "CPU"
    print(f"Calculadora: PyTorch {torch.__version__} · {nombre} · bf16"
          f"{' · torch.compile' if COMPILAR else ''}")

    ruta_tok = os.path.join(CARPETA, "tokenizador.json")
    tok = Tokenizador.cargar(ruta_tok)
    # Archivo por archivo: ya no se junta todo el texto en la RAM (oom-kill).
    tokens, letras = tokens_y_letras(tok, ruta_tok)
    print(f"Texto total: {letras / 1e6:.1f} millones de letras")
    with open(os.path.join(CARPETA, "tokens_actuales.json"), "w") as f:
        json.dump({"total": int(len(tokens))}, f)   # para el lector
    print(f"Tokenizador: {len(tok.vocabulario)} piezas, {len(tokens):,} tokens")

    ruta_modelo = os.path.join(CARPETA, "jarvis_v0.npz")
    if not os.path.exists(ruta_modelo):
        raise SystemExit(f"No encontré {ruta_modelo}: empieza con Mileen.")
    modelo = JarvisGPT.desde_npz(ruta_modelo).to(DISPOSITIVO)
    hechos_antes = 0
    ruta_progreso = os.path.join(CARPETA, "progreso.json")
    if os.path.exists(ruta_progreso):
        hechos_antes = json.load(open(ruta_progreso))["pasos_hechos"]
    pasos_modelo = JarvisGPT.pasos_en_npz(ruta_modelo)
    if pasos_modelo is not None and pasos_modelo != hechos_antes:
        print(f"⚠️ progreso.json dice {hechos_antes:,} pero el cerebro es del "
              f"paso {pasos_modelo:,}: le creo al cerebro")
        hechos_antes = pasos_modelo
    n = sum(p.numel() for p in modelo.parameters())
    print(f"🧠 Jarvis: {n:,} parámetros · sigue desde el paso {hechos_antes:,}")

    tokens_prueba, hueco = validacion_fija(tokens, len(tok.vocabulario))

    optim = crear_optimizador(modelo)
    calentar = CALENTAR
    ruta_pt = os.path.join(CARPETA, "optimizador_pt.pt")
    ruta_mileen = os.path.join(CARPETA, "optimizador_v0.npz")
    if os.path.exists(ruta_pt):
        try:
            guardado = torch.load(ruta_pt, map_location=DISPOSITIVO)
            if "estado" in guardado:       # formato nuevo, con su paso
                if guardado["pasos"] != hechos_antes:
                    raise ValueError(f"es del paso {guardado['pasos']:,} y el "
                                     f"cerebro del {hechos_antes:,}")
                guardado = guardado["estado"]
            optim.load_state_dict(guardado)
            calentar = 0
            print("🧭 Optimizador: sigue con su memoria (PyTorch)")
        except Exception as e:  # noqa: BLE001 - el modelo cambió de tamaño
            print(f"🧭 Optimizador guardado no le queda ({e}); nuevo")
    elif os.path.exists(ruta_mileen) and optimizador_desde_mileen(
            modelo, optim, ruta_mileen):
        calentar = 0
        print("🧭 Optimizador: memoria pasada de Mileen a PyTorch")
    inicio_calentar = hechos_antes
    try:
        crecio = json.load(open(os.path.join(CARPETA, "crecio.json")))["paso"]
    except (OSError, ValueError, KeyError):
        crecio = None
    if crecio is not None and hechos_antes - crecio < CALENTAR_CRECER:
        calentar, inicio_calentar = CALENTAR_CRECER, crecio
        print(f"🌱 Recién crecido: la tasa sube despacio "
              f"({hechos_antes - crecio:,} de {CALENTAR_CRECER:,} pasos)")
    elif calentar:
        print(f"🧭 Optimizador: nuevo (sube la tasa suave {CALENTAR} pasos)")

    def tasa_fn(paso):
        if paso <= META or CICLO_META <= META:
            return tasa_coseno(paso, TASA, TASA / 10, META, calentar=calentar,
                               inicio=inicio_calentar)
        minima = TASA / 10
        p = paso - META
        avance = min(p / (CICLO_META - META), 1.0)
        tasa = minima + 0.5 * (CICLO_TASA - minima) * (1 + math.cos(math.pi * avance))
        if p < CICLO_CALENTAR:      # sube suave desde el mínimo, sin brincos
            tasa = minima + (tasa - minima) * p / CICLO_CALENTAR
        if calentar and paso - inicio_calentar < calentar:
            tasa *= (paso - inicio_calentar + 1) / calentar
        return tasa

    t = modelo.config["contexto"]
    rapido = modelo
    if COMPILAR:
        # torch.compile se arma en la primera vuelta: se prueba aquí para
        # que, si falla, siga sin compilar en lugar de tronar el entrenamiento.
        try:
            rapido = torch.compile(modelo)
            x, y = lote_al_azar(tokens, t, LOTE, np.random.default_rng(0), hueco)
            with contexto_mixto():
                _, perdida = rapido(x, y)
            perdida.backward()
            optim.zero_grad(set_to_none=True)
            print("⚡ torch.compile listo")
        except Exception as e:  # noqa: BLE001
            print(f"(torch.compile no se pudo: {str(e)[:200]}; sigo sin compilar)")
            optim.zero_grad(set_to_none=True)
            rapido = modelo
    print(f"Tasa ahora: {tasa_fn(hechos_antes + 1):.2e} · lote {LOTE} × "
          f"{ACUMULAR} acumulados · meta {META:,} pasos · ciclo 2 hasta "
          f"{CICLO_META:,} (máx {CICLO_TASA:.1e})")
    prueba_inicio = evaluar(modelo, tokens_prueba, lote=LOTE)
    print(f"Error de prueba al empezar: {prueba_inicio:.3f}\n")
    anotar_ficha(parametros=n, **{k: modelo.config[k] for k in
                                  ("capas", "d", "cabezas", "contexto",
                                   "vocabulario")},
                 letras=letras, tokens=len(tokens), pasos=hechos_antes,
                 meta=META, meta_ciclo=CICLO_META, lote=LOTE * ACUMULAR,
                 motor="PyTorch", gpu=torch.cuda.get_device_name(0) if GPU else "CPU",
                 error_prueba=prueba_inicio)

    bloque = max(PASOS // 6, 1)
    avisar = max(bloque // 2, 1)
    t0 = time.time()
    for ronda in range(PASOS // bloque):
        azar = np.random.default_rng(hechos_antes + ronda)
        hechos_ronda = hechos_antes + ronda * bloque
        historial = []
        for paso in range(1, bloque + 1):
            tasa = tasa_fn(hechos_ronda + paso)
            for g in optim.param_groups:
                g["lr"] = tasa
            optim.zero_grad(set_to_none=True)
            suma = torch.zeros((), device=DISPOSITIVO)
            for _ in range(ACUMULAR):
                x, y = lote_al_azar(tokens, t, LOTE, azar, hueco)
                with contexto_mixto():
                    _, perdida = rapido(x, y)
                (perdida / ACUMULAR).backward()
                suma += perdida.detach()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            optim.step()
            historial.append(suma / ACUMULAR)
            if paso % avisar == 0 or paso == 1:
                reciente = torch.stack(historial[-avisar:]).mean()
                seg = (time.time() - t0) / max(ronda * bloque + paso, 1)
                print(f"paso {paso}/{bloque} · error {float(reciente):.3f} · "
                      f"{seg:.2f} s por paso{' · GPU' if GPU else ''}", flush=True)
        hechos = hechos_ronda + bloque
        if not all(torch.isfinite(p).all() for p in modelo.parameters()):
            print("🛑 Jarvis se descompuso en esta ronda (números inválidos).")
            print("   NO lo guardé: tu Jarvis de la ronda anterior está a salvo.")
            raise SystemExit(1)
        guardar(modelo, optim, hechos)
        prueba = evaluar(modelo, tokens_prueba, lote=LOTE)
        tokens_seg = (ronda + 1) * bloque * LOTE * ACUMULAR * t / (time.time() - t0)
        anotar_ficha(pasos=hechos, error_prueba=prueba, tokens_seg=int(tokens_seg),
                     s_por_paso=round((time.time() - t0) / ((ronda + 1) * bloque), 3),
                     tasa=tasa)
        print(f"--- {hechos:,} pasos en total · {time.time() - t0:.0f} s · "
              f"{tokens_seg:,.0f} tokens/s · tasa {tasa:.2e} · "
              f"🧪 error de prueba {prueba:.3f} · 💾 guardado · "
              "así escribe Jarvis ahora:", flush=True)
        modelo.eval()
        for inicio in INICIOS:
            ids = modelo.generar(tok.codificar(inicio), cuantos=40,
                                 temperatura=0.8, semilla=ronda)
            print("   " + tok.decodificar(ids).replace("\n", " ")[:160])
        modelo.train()
        print(flush=True)

    print(f"✅ Listo. Jarvis quedó guardado en {CARPETA}/ (formato Mileen)")


if __name__ == "__main__":
    main()
