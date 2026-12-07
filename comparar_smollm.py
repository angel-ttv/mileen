"""Mileen: ¿qué tan bueno es Jarvis? Comparado contra SmolLM2-360M.

Idea (consejo de Tech Cancún IA): medir a Jarvis contra un modelo abierto de
tamaño parecido, con el MISMO texto en español que ninguno de los dos usó
para aprender.

Cómo se compara si cada uno tiene su propio diccionario (tokenizador):
  - Con "bits por byte" (bpb): cuántos bits de sorpresa le cuesta a cada
    modelo cada byte del texto. No depende del tokenizador, así que es justo.
    Menos es mejor.
  - Los dos ven exactamente los mismos pedazos de texto (cortados para que
    quepan en los 512 tokens de contexto de Jarvis).

De dónde sale el texto: la parte de PRUEBA (test) de FineWeb-2 en español.
Jarvis aprende de la parte de entrenamiento (train) de FineWeb2-HQ, así que
este texto no lo ha visto.

Uso en Colab (con GPU si se puede):
    !pip install -q datasets transformers
    !gcloud storage cp gs://jarvis-cerebro-jarvis-516620/jarvis/jarvis_v0.npz \\
        gs://jarvis-cerebro-jarvis-516620/jarvis/tokenizador.json jarvis/
    !cd mileen && JARVIS_CARPETA=../jarvis python comparar_smollm.py --docs 300

Nota: SmolLM2 se usa SOLO para medir; nada de él entra a Jarvis.
"""
import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bajar_web import letras_conocidas, limpiar, patron_raras  # noqa: E402
from jarvis_pt.modelo import JarvisGPT  # noqa: E402
from tokenizador import Tokenizador  # noqa: E402

CARPETA = os.environ.get("JARVIS_CARPETA", "jarvis")
OTRO = "HuggingFaceTB/SmolLM2-360M"


def textos_de_prueba(cuantos, letras_max, conocidas):
    """Pedazos de texto en español que ninguno de los dos vio."""
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-2", "spa_Latn", split="test",
                      streaming=True)
    for pagina in ds:
        # Solo páginas con letras que Jarvis conoce: si no, sería injusto.
        texto = limpiar(pagina["text"], conocidas)
        if texto is None:
            continue
        yield texto[:letras_max]
        cuantos -= 1
        if cuantos <= 0:
            return


@torch.no_grad()
def nats_jarvis(modelo, tok, texto, dispositivo):
    """Sorpresa total (en nats) de Jarvis al leer el texto, y los bytes que
    predijo (todo menos el primer token, que nadie puede adivinar)."""
    ids = tok.codificar(texto)[: modelo.config["contexto"]]
    if len(ids) < 2:
        return 0.0, 0, ""
    x = torch.tensor([ids], device=dispositivo)
    calif = modelo(x)[0, :-1].float()
    nats = F.cross_entropy(calif, x[0, 1:], reduction="sum").item()
    usado = tok.decodificar(ids)
    primero = tok.decodificar(ids[:1])
    return nats, len(usado.encode("utf-8")) - len(primero.encode("utf-8")), usado


@torch.no_grad()
def nats_otro(modelo, tok, texto, dispositivo):
    ids = tok(texto, return_tensors="pt",
              add_special_tokens=False).input_ids.to(dispositivo)
    if ids.shape[1] < 2:
        return 0.0, 0
    calif = modelo(ids).logits[0, :-1].float()
    nats = F.cross_entropy(calif, ids[0, 1:], reduction="sum").item()
    primero = tok.decode(ids[0, :1])
    return nats, len(texto.encode("utf-8")) - len(primero.encode("utf-8"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--docs", type=int, default=300)
    p.add_argument("--letras", type=int, default=1500,
                   help="letras por pedazo (se recortan a 512 tokens de Jarvis)")
    args = p.parse_args()

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    ruta_tok = os.path.join(CARPETA, "tokenizador.json")
    tok = Tokenizador.cargar(ruta_tok)
    jarvis = JarvisGPT.desde_npz(os.path.join(CARPETA, "jarvis_v0.npz"))
    jarvis = jarvis.to(dispositivo).eval()
    n_j = sum(q.numel() for q in jarvis.parameters())

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok_o = AutoTokenizer.from_pretrained(OTRO)
    otro = AutoModelForCausalLM.from_pretrained(OTRO).to(dispositivo).eval()
    n_o = sum(q.numel() for q in otro.parameters())

    conocidas = patron_raras(letras_conocidas(CARPETA))
    total = {"jarvis": [0.0, 0], "otro": [0.0, 0]}
    for i, texto in enumerate(textos_de_prueba(args.docs, args.letras,
                                                conocidas), 1):
        nats, bytes_j, usado = nats_jarvis(jarvis, tok, texto, dispositivo)
        if not bytes_j:
            continue
        # SmolLM2 lee EXACTAMENTE el mismo pedazo que cupo en Jarvis.
        nats_o, bytes_o = nats_otro(otro, tok_o, usado, dispositivo)
        total["jarvis"][0] += nats
        total["jarvis"][1] += bytes_j
        total["otro"][0] += nats_o
        total["otro"][1] += bytes_o
        if i % 50 == 0:
            print(f"   {i} pedazos…", flush=True)

    def bpb(t):
        return t[0] / math.log(2) / max(t[1], 1)

    bj, bo = bpb(total["jarvis"]), bpb(total["otro"])
    print("\n📏 Bits por byte en español (menos es mejor):")
    print(f"   Jarvis      ({n_j / 1e6:.0f} M): {bj:.3f}")
    print(f"   SmolLM2-360M ({n_o / 1e6:.0f} M): {bo:.3f}")
    gana = "Jarvis" if bj < bo else "SmolLM2"
    print(f"   👉 Gana {gana} por {abs(bj - bo) / max(bj, bo) * 100:.1f}%")
    with open(os.path.join(CARPETA, "comparacion_smollm.json"), "w") as f:
        json.dump({"jarvis_bpb": bj, "smollm2_bpb": bo, "docs": args.docs,
                   "jarvis_parametros": n_j}, f, indent=1)


if __name__ == "__main__":
    main()
