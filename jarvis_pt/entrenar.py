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
COMPILAR = GPU and os.environ.get("JARVIS_COMPILAR", "1") == "1"
CALENTAR = ej.CALENTAR
PRUEBA = ej.PRUEBA
INICIOS = ej.INICIOS


def lote_al_azar(tokens, t, lote, azar):
    inicios = azar.integers(0, len(tokens) - t - 1, size=lote)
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


def guardar(modelo, optim, hechos):
    ruta_modelo = os.path.join(CARPETA, "jarvis_v0.npz")
    temporal = ruta_modelo.replace(".npz", ".tmp.npz")
    modelo.guardar_npz(temporal)
    os.replace(temporal, ruta_modelo)
    ruta_optim = os.path.join(CARPETA, "optimizador_pt.pt")
    torch.save(optim.state_dict(), ruta_optim + ".tmp")
    os.replace(ruta_optim + ".tmp", ruta_optim)
    with open(os.path.join(CARPETA, "progreso.json"), "w") as f:
        json.dump({"pasos_hechos": hechos}, f)


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    nombre = torch.cuda.get_device_name(0) if GPU else "CPU"
    print(f"Calculadora: PyTorch {torch.__version__} · {nombre} · bf16"
          f"{' · torch.compile' if COMPILAR else ''}")

    texto = ej.juntar_texto()
    print(f"Texto total: {len(texto) / 1e6:.1f} millones de letras")
    ruta_tok = os.path.join(CARPETA, "tokenizador.json")
    tok = Tokenizador.cargar(ruta_tok)
    tokens = ej.tokens_con_memoria(tok, texto, ruta_tok)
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
    n = sum(p.numel() for p in modelo.parameters())
    print(f"🧠 Jarvis: {n:,} parámetros · sigue desde el paso {hechos_antes:,}")

    corte = int(len(tokens) * (1 - PRUEBA))
    tokens_prueba, tokens = tokens[corte:], tokens[:corte]

    optim = crear_optimizador(modelo)
    calentar = CALENTAR
    ruta_pt = os.path.join(CARPETA, "optimizador_pt.pt")
    ruta_mileen = os.path.join(CARPETA, "optimizador_v0.npz")
    if os.path.exists(ruta_pt):
        try:
            optim.load_state_dict(torch.load(ruta_pt, map_location=DISPOSITIVO))
            calentar = 0
            print("🧭 Optimizador: sigue con su memoria (PyTorch)")
        except Exception as e:  # noqa: BLE001 - el modelo cambió de tamaño
            print(f"🧭 Optimizador guardado no le queda ({e}); nuevo")
    elif os.path.exists(ruta_mileen) and optimizador_desde_mileen(
            modelo, optim, ruta_mileen):
        calentar = 0
        print("🧭 Optimizador: memoria pasada de Mileen a PyTorch")
    if calentar:
        print(f"🧭 Optimizador: nuevo (sube la tasa suave {CALENTAR} pasos)")

    def tasa_fn(paso):
        return tasa_coseno(paso, TASA, TASA / 10, META, calentar=calentar,
                           inicio=hechos_antes)

    t = modelo.config["contexto"]
    rapido = modelo
    if COMPILAR:
        # torch.compile se arma en la primera vuelta: se prueba aquí para
        # que, si falla, siga sin compilar en lugar de tronar el entrenamiento.
        try:
            rapido = torch.compile(modelo)
            x, y = lote_al_azar(tokens, t, LOTE, np.random.default_rng(0))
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
          f"{ACUMULAR} acumulados · meta {META:,} pasos")
    print(f"Error de prueba al empezar: {evaluar(modelo, tokens_prueba, lote=LOTE):.3f}\n")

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
                x, y = lote_al_azar(tokens, t, LOTE, azar)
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
