"""Mileen: platica con Jarvis CON VOZ.

Tú hablas → el navegador te escucha → Jarvis contesta → el navegador lo dice
en voz alta. Y Jarvis sigue aprendiendo de cada plática (igual que en
criar_jarvis.py).

En tu PC (Windows), dentro de la carpeta mileen:
    pip install flask numpy
    python voz_jarvis.py
Luego abre en Chrome o Edge:  http://localhost:5000
y aprieta el botón del micrófono.

Dónde busca a Jarvis: la carpeta "jarvis" junto a este archivo, o la que
pongas en JARVIS_CARPETA. Copia ahí, desde tu Drive, tokenizador.json y
jarvis_bebe.npz (o jarvis_v0.npz).

Ojo (honesto):
  - El cerebro de Jarvis es 100% tuyo. Pero escuchar y hablar los hace el
    navegador (Chrome usa los servidores de Google para entender tu voz).
    Más adelante se puede cambiar por una voz propia o local.
  - Sin GPU, cada respuesta tarda unos segundos. Es normal.
"""
import os
import threading
import time

from flask import Flask, jsonify, request

from criar_jarvis import anotar, repasar, responder
from gpt import GPT, AdamW
from tensor import EN_GPU
from tokenizador import Tokenizador

CARPETA = os.environ.get("JARVIS_CARPETA", "jarvis")
APRENDER = os.environ.get("JARVIS_APRENDER", "1") != "0"
# Contraseña: si la pones, solo entra quien abra  la-dirección/?clave=TU_CLAVE
CLAVE = os.environ.get("JARVIS_CLAVE", "")

app = Flask(__name__)
candado = threading.Lock()   # una plática a la vez
estado = {"historia": "", "cambios": 0}

tok = Tokenizador.cargar(os.path.join(CARPETA, "tokenizador.json"))
RUTA_BEBE = os.path.join(CARPETA, "jarvis_bebe.npz")
for _ruta in (RUTA_BEBE, os.path.join(CARPETA, "jarvis_platica.npz"),
              os.path.join(CARPETA, "jarvis_v0.npz")):
    if os.path.exists(_ruta):
        modelo = GPT.cargar(_ruta)
        print(f"👶 Cargué {os.path.basename(_ruta)} "
              f"({modelo.cuantos_parametros():,} parámetros) · "
              f"{'GPU' if EN_GPU else 'CPU'}")
        break
else:
    raise SystemExit(f"No encontré a Jarvis en {CARPETA}/")

optim = AdamW(modelo.parametros(), tasa=2e-5)
SALTOS = {i for i, p in enumerate(tok.vocabulario) if "\n" in p}
PLATICAS = os.path.join(CARPETA, "platicas", "voz.txt")


def guardar():
    temporal = RUTA_BEBE.replace(".npz", ".tmp.npz")
    modelo.guardar(temporal)
    os.replace(temporal, RUTA_BEBE)


PAGINA = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Jarvis</title>
<style>
  body{margin:0;font-family:system-ui,sans-serif;background:#0b0f17;color:#e6edf3;
       display:flex;flex-direction:column;align-items:center;min-height:100vh}
  h1{font-weight:600;letter-spacing:.2em;margin:32px 0 8px}
  #estado{color:#8b98a9;height:1.4em}
  #mic{width:120px;height:120px;border-radius:50%;border:none;margin:28px;
       background:radial-gradient(circle,#38bdf8,#0369a1);color:#fff;font-size:44px;
       cursor:pointer;box-shadow:0 0 40px #38bdf855;transition:transform .15s}
  #mic.oyendo{transform:scale(1.12);box-shadow:0 0 70px #38bdf8}
  #chat{width:min(640px,92vw);display:flex;flex-direction:column;gap:10px;padding-bottom:40px}
  .tu,.jarvis{padding:10px 14px;border-radius:14px;max-width:80%}
  .tu{align-self:flex-end;background:#1f6feb}
  .jarvis{align-self:flex-start;background:#161b22;border:1px solid #30363d}
  form{display:flex;gap:8px;width:min(640px,92vw);margin-bottom:12px}
  input{flex:1;padding:10px;border-radius:10px;border:1px solid #30363d;background:#0d1117;color:#e6edf3}
  button.b{padding:10px 14px;border-radius:10px;border:none;background:#238636;color:#fff;cursor:pointer}
</style></head><body>
<h1>JARVIS</h1><div id="estado">Aprieta el micrófono y háblale</div>
<button id="mic" title="Hablar">🎙️</button>
<form id="f"><input id="t" placeholder="…o escríbele aquí"><button class="b">Enviar</button>
<button class="b" type="button" id="nuevo" style="background:#30363d">Nueva plática</button></form>
<div id="chat"></div>
<script>
const chat=document.getElementById('chat'),estado=document.getElementById('estado'),mic=document.getElementById('mic');
function burbuja(txt,quien){const d=document.createElement('div');d.className=quien;d.textContent=txt;chat.prepend(d);}
function decir(txt){try{speechSynthesis.cancel();const u=new SpeechSynthesisUtterance(txt);u.lang='es-MX';
  const v=speechSynthesis.getVoices().find(v=>v.lang.startsWith('es'));if(v)u.voice=v;speechSynthesis.speak(u);}catch(e){}}
async function enviar(txt){if(!txt.trim())return;burbuja(txt,'tu');estado.textContent='Jarvis está pensando…';
  try{const r=await fetch('/hablar'+location.search,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({texto:txt})});
    const j=await r.json();burbuja(j.respuesta||'…','jarvis');decir(j.respuesta);estado.textContent='Listo';}
  catch(e){estado.textContent='No pude hablar con Jarvis (¿sigue corriendo voz_jarvis.py?)';}}
document.getElementById('f').onsubmit=e=>{e.preventDefault();const t=document.getElementById('t');enviar(t.value);t.value='';};
document.getElementById('nuevo').onclick=async()=>{await fetch('/nuevo'+location.search,{method:'POST'});chat.innerHTML='';estado.textContent='Nueva plática';};
const Rec=window.SpeechRecognition||window.webkitSpeechRecognition;
if(!Rec){estado.textContent='Este navegador no escucha voz: usa Chrome o Edge (o escríbele).';}
else{const rec=new Rec();rec.lang='es-MX';rec.interimResults=false;
  rec.onstart=()=>{mic.classList.add('oyendo');estado.textContent='Te escucho…';};
  rec.onend=()=>mic.classList.remove('oyendo');
  rec.onerror=e=>{estado.textContent='No te escuché ('+e.error+')';};
  rec.onresult=e=>enviar(e.results[0][0].transcript);
  mic.onclick=()=>{speechSynthesis.cancel();rec.start();};}
</script></body></html>"""


@app.before_request
def revisar_clave():
    if CLAVE and request.args.get("clave") != CLAVE:
        return "🔒 Jarvis es privado.", 403


@app.get("/")
def inicio():
    return PAGINA


@app.post("/hablar")
def hablar():
    texto = (request.get_json(silent=True) or {}).get("texto", "").strip()
    if not texto:
        return jsonify(respuesta="")
    with candado:
        estado["historia"] += f"Tú: {texto}\n"
        respuesta = responder(modelo, tok, estado["historia"], SALTOS, 0.7)
        estado["historia"] += f"Jarvis: {respuesta}\n"
        if APRENDER:
            repasar(modelo, tok, optim, estado["historia"], 4)
            estado["cambios"] += 1
            if estado["cambios"] % 10 == 0:
                guardar()
    return jsonify(respuesta=respuesta)


@app.post("/nuevo")
def nuevo():
    with candado:
        if estado["historia"]:
            anotar(PLATICAS, estado["historia"] + "\n")
        estado["historia"] = ""
        if APRENDER:
            guardar()
    return jsonify(ok=True)


if __name__ == "__main__":
    print("🎙️ Abre en Chrome: http://localhost:5000")
    try:
        app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)))
    finally:
        with candado:
            if estado["historia"]:
                anotar(PLATICAS, estado["historia"] + "\n")
            if APRENDER:
                guardar()
                print(f"💾 Jarvis guardado en {RUTA_BEBE}")
