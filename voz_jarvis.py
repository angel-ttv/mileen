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
import queue
import re
import threading
import time
from collections import OrderedDict

from flask import Flask, Response, jsonify, request, send_from_directory

import criar_jarvis
from criar_jarvis import anotar, repasar, responder
from gpt import GPT, AdamW
from investigar import (Libreta, es_fragmento, es_no, es_pregunta, es_si, es_tema,
                        juntar_pedazos, seguimiento,
                        investigar, parecido)
import tablero
from tensor import EN_GPU
from tokenizador import Tokenizador

CARPETA = os.environ.get("JARVIS_CARPETA", "jarvis")
APRENDER = os.environ.get("JARVIS_APRENDER", "1") != "0"
# Contraseña: si la pones, solo entra quien abra  la-dirección/?clave=TU_CLAVE
CLAVE = os.environ.get("JARVIS_CLAVE", "")
# Página pública (charla/): escuchar en todas las direcciones y aprender
# poquito por mensaje para que la CPU no se tarde mucho.
HOST = os.environ.get("JARVIS_HOST", "127.0.0.1")
PASOS = int(os.environ.get("JARVIS_PASOS_CHARLA", "4"))
# 👍 y ✏️ repasan más que una plática normal (como /bien y /asi).
PASOS_PREMIO = int(os.environ.get("JARVIS_PASOS_PREMIO",
                                  criar_jarvis.PASOS_PREMIO))
criar_jarvis.LOTE = int(os.environ.get("JARVIS_LOTE_CHARLA", criar_jarvis.LOTE))
MAX_TEXTO = 300          # letras por mensaje
MAX_PERSONAS = 500       # pláticas abiertas a la vez (las más viejas se cierran)
ESPERA = 120             # segundos máximos esperando turno

# Botón 💛 Apoyar: tu link de donaciones (Mercado Pago, PayPal, Ko-fi...),
# en JARVIS_DONAR o en el archivo donar.txt de la carpeta de Jarvis (se lee
# cada vez, no hay que reiniciar). Si no hay link, el botón no aparece.
DONAR = os.environ.get("JARVIS_DONAR", "")
ESTATICO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "estatico")

app = Flask(__name__)
candado = threading.Lock()   # Jarvis piensa una cosa a la vez
estado = {"cambios": 0, "sin_guardar": 0, "lecciones": 0}
# Cada persona (cada navegador) tiene su propia plática.
historias = OrderedDict()
# "¿Te refieres a Python?": lo que Jarvis le preguntó a cada persona.
aclaraciones = {}
por_aprender = queue.Queue(maxsize=50)

tok = Tokenizador.cargar(os.path.join(CARPETA, "tokenizador.json"))
RUTA_BEBE = os.path.join(CARPETA, "jarvis_bebe.npz")
for _ruta in (RUTA_BEBE, os.path.join(CARPETA, "jarvis_platica.npz"),
              os.path.join(CARPETA, "jarvis_v0.npz")):
    if os.path.exists(_ruta):
        modelo = GPT.cargar(_ruta)
        if modelo.config["vocabulario"] != len(tok.vocabulario):
            # Cerebro de antes de cambiar el tokenizador: no se entienden.
            print(f"⏭️ Salto {os.path.basename(_ruta)}: es del tokenizador de "
                  f"{modelo.config['vocabulario']} piezas, no de "
                  f"{len(tok.vocabulario)}.")
            continue
        print(f"👶 Cargué {os.path.basename(_ruta)} "
              f"({modelo.cuantos_parametros():,} parámetros) · "
              f"{'GPU' if EN_GPU else 'CPU'}")
        break
else:
    raise SystemExit(f"No encontré a Jarvis (con este tokenizador) en {CARPETA}/")

if APRENDER and modelo.cuantos_parametros() > 150_000_000:
    # Un Jarvis grande no cabe en la RAM de la página si además aprende
    # (el optimizador ocupa 3 veces el cerebro). Lo aprobado en el tablero
    # igual le llega: lo aprende la GPU en la ronda de pláticas de la noche.
    print("🧠 Jarvis es grande: la página solo platica, no aprende aquí.")
    APRENDER = False
optim = AdamW(modelo.parametros(), tasa=2e-5) if APRENDER else None
SALTOS = {i for i, p in enumerate(tok.vocabulario) if "\n" in p}
PLATICAS = os.path.join(CARPETA, "platicas", "voz.txt")
# Lo premiado y corregido también le llega al Jarvis grande al entrenar.
MIS_TEXTOS = os.path.join(CARPETA, "mis_textos", "voz.txt")
# Lo que Jarvis investiga en Wikipedia/DuckDuckGo: el Jarvis grande lo lee
# en su siguiente vuelta de la GPU (nube/inicio.sh lo copia).
INVESTIGADO = os.path.join(CARPETA, "mis_textos", "investigado.txt")
INVESTIGAR = os.environ.get("JARVIS_INVESTIGAR", "1") != "0"
# Libreta: lo ya investigado se contesta al instante, sin internet.
libreta = Libreta(os.path.join(CARPETA, "libreta.json"))
print(f"📒 Libreta: {len(libreta)} tema(s) investigados")


def _contar_lecciones():
    """Cuántas cosas le ha enseñado la gente (👍, ✏️, 📚 e investigado)."""
    total = 0
    for ruta in (MIS_TEXTOS, INVESTIGADO):
        try:
            with open(ruta, encoding="utf-8") as f:
                total += sum(1 for linea in f if linea.startswith("Tú: "))
        except OSError:
            pass
    return total


estado["lecciones"] = _contar_lecciones()


def guardar():
    estado["sin_guardar"] = 0
    temporal = RUTA_BEBE.replace(".npz", ".tmp.npz")
    modelo.guardar(temporal)
    os.replace(temporal, RUTA_BEBE)


PAGINA = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Jarvis</title>
<link rel="manifest" href="/manifest.json">
<meta name="theme-color" content="#0b0f17">
<link rel="icon" href="/estatico/icono-192.png">
<link rel="apple-touch-icon" href="/estatico/icono-192.png">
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
  form{display:flex;flex-wrap:wrap;gap:8px;width:min(640px,92vw);margin-bottom:12px}
  input{flex:1 1 180px;min-width:0;padding:10px;border-radius:10px;border:1px solid #30363d;background:#0d1117;color:#e6edf3}
  .botones{display:flex;gap:6px;margin-top:6px}
  .botones button{border:1px solid #30363d;background:#0d1117;color:#e6edf3;
       border-radius:8px;padding:4px 10px;cursor:pointer;font-size:14px}
  .fuente{display:block;margin-top:6px;font-size:12px;color:#8b98a9}
  .fuente a{color:#58a6ff}
  #ayuda{display:flex;gap:8px;flex-wrap:wrap;justify-content:center;width:min(640px,92vw);margin-bottom:12px}
  #ayuda button,#ayuda a{padding:8px 12px;border-radius:10px;border:1px solid #30363d;background:#161b22;
       color:#e6edf3;cursor:pointer;font-size:14px;text-decoration:none}
  #lecciones{color:#8b98a9;font-size:13px;margin-bottom:8px}
  button.b{padding:10px 14px;border-radius:10px;border:none;background:#238636;color:#fff;cursor:pointer}
</style></head><body>
<h1>JARVIS</h1><div id="estado">Aprieta el micrófono y háblale</div>
<button id="mic" title="Hablar">🎙️</button>
<form id="f"><input id="t" placeholder="…o escríbele aquí"><button class="b">Enviar</button>
<button class="b" type="button" id="buscar" title="Investigar en internet" style="background:#1f6feb">🔍</button>
<button class="b" type="button" id="nuevo" style="background:#30363d">Nueva plática</button></form>
<div id="lecciones"></div>
<div id="ayuda">
  <button type="button" id="ensenar">📚 Enséñale algo</button>
  <button type="button" id="instalar" style="display:none">📲 Instalar app</button>
  <a id="donar" target="_blank" rel="noopener" style="display:none">💛 Apoyar a Jarvis</a>
</div>
<div id="chat"></div>
<p style="color:#8b98a9;font-size:12px;max-width:92vw;text-align:center">Jarvis es una IA hecha desde cero y todavía está aprendiendo: puede decir cosas sin sentido. Aprende de lo que le dices, así que no compartas datos personales.</p>
<script>
let quien=null;try{quien=localStorage.getItem('jarvis_quien');}catch(e){}
if(!quien){quien=Math.random().toString(36).slice(2)+Date.now().toString(36);try{localStorage.setItem('jarvis_quien',quien);}catch(e){}}
const chat=document.getElementById('chat'),estado=document.getElementById('estado'),mic=document.getElementById('mic');
function burbuja(txt,quien,fuente,deLibreta){const d=document.createElement('div');d.className=quien;d.textContent=txt;
  if(fuente){const f=document.createElement('span');f.className='fuente';f.append(deLibreta?'📒 Ya lo sabía: ':'🔎 Lo investigué: ');
    const a=document.createElement('a');a.href=fuente;a.target='_blank';a.rel='noopener';
    try{a.textContent=new URL(fuente).hostname;}catch(e){a.textContent='fuente';}f.append(a);d.append(f);}
  if(quien==='jarvis'&&txt&&txt!=='…'){document.querySelectorAll('.botones').forEach(b=>b.remove());
    const b=document.createElement('div');b.className='botones';
    const bien=document.createElement('button');bien.textContent='👍 Bien';
    const asi=document.createElement('button');asi.textContent='✏️ Corregir';
    bien.onclick=async()=>{b.remove();estado.textContent='⭐ ¡Premiado! Va a repetir más eso.';
      await fetch('/premiar'+location.search,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({quien})});};
    asi.onclick=async()=>{const c=prompt('¿Qué debió contestar Jarvis?');if(!c||!c.trim())return;b.remove();
      d.textContent=c.trim();estado.textContent='✏️ Corregido: va a aprender la respuesta buena.';
      await fetch('/corregir'+location.search,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({quien,texto:c})});};
    b.append(bien,asi);d.append(b);}
  chat.prepend(d);}
function decir(txt){try{speechSynthesis.cancel();const u=new SpeechSynthesisUtterance(txt);u.lang='es-MX';
  const v=speechSynthesis.getVoices().find(v=>v.lang.startsWith('es'));if(v)u.voice=v;speechSynthesis.speak(u);}catch(e){}}
async function enviar(txt,investigar){if(!txt.trim())return;burbuja(txt,'tu');
  estado.textContent=investigar?'🔎 Jarvis está investigando…':'Jarvis está pensando…';
  try{const r=await fetch('/hablar'+location.search,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({texto:txt,quien,investigar:!!investigar})});
    const j=await r.json();burbuja(j.respuesta||'…','jarvis',j.fuente,j.libreta);decir(j.respuesta);estado.textContent='Listo';}
  catch(e){estado.textContent='No pude hablar con Jarvis. Intenta otra vez en un momento.';}}
document.getElementById('f').onsubmit=e=>{e.preventDefault();const t=document.getElementById('t');enviar(t.value);t.value='';};
document.getElementById('buscar').onclick=()=>{const t=document.getElementById('t');
  if(!t.value.trim()){estado.textContent='Escribe qué quieres que investigue y aprieta 🔍';return;}enviar(t.value,true);t.value='';};
document.getElementById('nuevo').onclick=async()=>{await fetch('/nuevo'+location.search,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({quien})});chat.innerHTML='';estado.textContent='Nueva plática';};
async function cargarEstado(){try{const r=await fetch('/estado'+location.search);const j=await r.json();
  document.getElementById('lecciones').textContent='🧠 La gente le ha enseñado '+j.lecciones.toLocaleString('es-MX')+(j.lecciones===1?' cosa':' cosas')+' a Jarvis';
  if(j.donar){const d=document.getElementById('donar');d.href=j.donar;d.style.display='';}}catch(e){}}
cargarEstado();
document.getElementById('ensenar').onclick=async()=>{
  const p=prompt('📚 ¿Qué le preguntarían a Jarvis?\\n(ej. ¿Qué es un taller mecánico?)');if(!p||!p.trim())return;
  const r=prompt('¿Y qué debería contestar?');if(!r||!r.trim())return;
  try{const x=await fetch('/ensenar'+location.search,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({quien,pregunta:p,respuesta:r})});
    const j=await x.json();estado.textContent=j.ok?'📚 ¡Gracias! Lo revisan y Jarvis lo aprende.':'No se pudo guardar, intenta otra vez.';cargarEstado();}
  catch(e){estado.textContent='No se pudo guardar, intenta otra vez.';}};
let instalar=null;window.addEventListener('beforeinstallprompt',e=>{e.preventDefault();instalar=e;
  document.getElementById('instalar').style.display='';});
document.getElementById('instalar').onclick=async()=>{if(!instalar)return;instalar.prompt();await instalar.userChoice;instalar=null;
  document.getElementById('instalar').style.display='none';};
if('serviceWorker' in navigator){navigator.serviceWorker.register('/sw.js').catch(()=>{});}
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
    libres = ("/manifest.json", "/sw.js", "/estatico/", "/admin")
    if request.path.startswith(libres):
        return None                     # ícono y datos de la app: públicos
    if CLAVE and request.args.get("clave") != CLAVE:
        return "🔒 Jarvis es privado.", 403


@app.get("/")
def inicio():
    return PAGINA


@app.get("/manifest.json")
def manifiesto():
    return jsonify(name="Jarvis", short_name="Jarvis",
                   description="Platica con Jarvis y enséñale cosas nuevas",
                   start_url="/" + (f"?clave={CLAVE}" if CLAVE else ""),
                   display="standalone", background_color="#0b0f17",
                   theme_color="#0b0f17", lang="es",
                   icons=[{"src": "/estatico/icono-192.png", "sizes": "192x192",
                           "type": "image/png"},
                          {"src": "/estatico/icono-512.png", "sizes": "512x512",
                           "type": "image/png", "purpose": "any maskable"}])


@app.get("/sw.js")
def trabajador():
    # Mínimo para que el celular deje instalarla como app (no guarda nada).
    return Response("self.addEventListener('fetch',()=>{});",
                    mimetype="application/javascript")


@app.get("/estatico/<path:archivo>")
def estatico(archivo):
    return send_from_directory(ESTATICO, archivo)


def link_donar():
    try:
        with open(os.path.join(CARPETA, "donar.txt"), encoding="utf-8") as f:
            link = f.read().strip()
    except OSError:
        link = DONAR
    return link if link.startswith("https://") else ""


@app.get("/estado")
def ver_estado():
    return jsonify(lecciones=estado["lecciones"], donar=link_donar())


def cerrar(quien):
    """Anota la plática de una persona y la olvida (ya quedó en el archivo)."""
    historia = historias.pop(quien, "")
    if historia:
        anotar(PLATICAS, historia + "\n")


def maestro():
    """Hilo aparte: Jarvis aprende de las pláticas sin hacer esperar a quien
    le acaba de hablar."""
    while True:
        historia, pasos = por_aprender.get()
        with candado:
            try:
                repasar(modelo, tok, optim, historia, pasos)
                estado["cambios"] += 1
                estado["sin_guardar"] += 1
                if estado["sin_guardar"] >= 10:
                    guardar()
            except Exception as e:          # que un error no tumbe la página
                print("⚠️ No pude aprender de una plática:", e)


@app.post("/hablar")
def hablar():
    datos = request.get_json(silent=True) or {}
    texto = str(datos.get("texto", "")).strip()[:MAX_TEXTO]
    quien = str(datos.get("quien", "anonimo"))[:64]
    if not texto:
        return jsonify(respuesta="")
    # ¿Pide un dato? Jarvis lo investiga (fuera del candado: es internet).
    hallado, aclarar, consulta = None, None, texto
    previa = historias.get(quien, "")
    ultima_de_jarvis = previa.rstrip("\n").rsplit("\n", 1)[-1]
    jarvis_pregunto = (ultima_de_jarvis.startswith("Jarvis:")
                       and ultima_de_jarvis.rstrip().endswith("?"))
    mias = [l[4:].strip() for l in previa.splitlines() if l.startswith("Tú:")]
    ultima_mia = mias[-1] if mias else ""
    pendiente = aclaraciones.pop(quien, None)   # (sugerencia, lo que escribió)
    if INVESTIGAR and pendiente and (es_si(texto) or es_no(texto)):
        # Contestó a "¿Te refieres a …?": sí -> la sugerencia; no -> lo suyo.
        consulta = pendiente[0] if es_si(texto) else pendiente[1]
        hallado = libreta.buscar(consulta) or investigar(consulta)
    elif INVESTIGAR and juntar_pedazos(texto, ultima_mia):
        # 'QUE NACIO PRIMERO' y luego 'EL HUEVO O LA GALLINA': una sola pregunta
        consulta = juntar_pedazos(texto, ultima_mia)
        hallado = libreta.buscar(consulta) or investigar(consulta)
    elif INVESTIGAR and seguimiento(texto, ultima_mia):
        # '¿Y las estrellas?' después de '¿De qué está compuesto el sol?'
        consulta = seguimiento(texto, ultima_mia)
        hallado = libreta.buscar(consulta) or investigar(consulta)
    elif INVESTIGAR and (datos.get("investigar") or es_pregunta(texto)
                         or es_tema(texto, jarvis_pregunto)):
        # ¿Error de dedo? (algo casi igual a lo que ya platicaron o a la libreta)
        # Solo palabras que dijo Jarvis (las de la persona pueden ser el error).
        dijo_jarvis = " ".join(l for l in previa.splitlines()
                               if l.startswith("Jarvis:"))
        candidatos = list(libreta.temas) + re.findall(
            r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{4,}", dijo_jarvis)
        sugerencia = parecido(texto, candidatos)
        if sugerencia:
            aclarar = sugerencia
            aclaraciones[quien] = (sugerencia, texto)
        else:
            hallado = libreta.buscar(texto) or investigar(texto)
    if not candado.acquire(timeout=ESPERA):
        return jsonify(respuesta="Estoy platicando con mucha gente. "
                                 "Intenta en un momento.")
    try:
        historia = historias.pop(quien, "") + f"Tú: {texto}\n"
        if not re.search(r"\w", texto):
            respuesta = "¿Qué me quieres preguntar? 🙂"
        elif INVESTIGAR and not hallado and es_fragmento(texto):
            respuesta = "Te escucho, ¿qué más? 🙂"
        elif aclarar:
            respuesta = f"¿Te refieres a {aclarar}?"
        elif hallado:
            respuesta = hallado["respuesta"]
        else:
            respuesta = responder(modelo, tok, historia, SALTOS, 0.7)
        historia += f"Jarvis: {respuesta}\n"
        historias[quien] = historia[-6000:]
        while len(historias) > MAX_PERSONAS:
            cerrar(next(iter(historias)))
    finally:
        candado.release()
    if aclarar:
        return jsonify(respuesta=respuesta)   # esto no se aprende
    # La lección se guarda con la pregunta de verdad (no con un "sí").
    if consulta != texto:
        texto = f"¿Qué es {consulta}?"
    if hallado and hallado["buscador"] == "libreta":
        # Ya lo sabía: contesta de su libreta. Lo repasa otra vez (así se le
        # queda más en el cerebro), pero no lo vuelve a guardar en el texto.
        if APRENDER:
            try:
                por_aprender.put_nowait((f"Tú: {texto}\nJarvis: {respuesta}",
                                         PASOS))
            except queue.Full:
                pass
        return jsonify(respuesta=respuesta, fuente=hallado["fuente"],
                       libreta=True)
    if hallado:
        libreta.anotar(consulta, hallado)
        # Texto real (no inventado por Jarvis): se guarda para el Jarvis
        # grande y la página también lo repasa como 👍.
        anotar(INVESTIGADO, f"{hallado['texto']}\n\n"
                            f"Tú: {texto}\nJarvis: {respuesta}\n\n")
        estado["lecciones"] += 1
        if APRENDER:
            try:
                por_aprender.put_nowait((f"Tú: {texto}\nJarvis: {respuesta}",
                                         PASOS_PREMIO))
            except queue.Full:
                pass
        return jsonify(respuesta=respuesta, fuente=hallado["fuente"])
    if APRENDER:
        try:
            por_aprender.put_nowait((historia[-6000:], PASOS))
        except queue.Full:
            pass                            # mucha gente: salta esta lección
    return jsonify(respuesta=respuesta)


def ultima_vuelta(quien):
    """La última pregunta y respuesta de esa persona: (antes, pregunta, respuesta)."""
    historia = historias.get(quien, "")
    corte = historia.rfind("Jarvis: ")
    if corte < 0:
        return None
    antes = historia[:corte]
    inicio = antes.rfind("Tú: ")
    if inicio < 0:
        return None
    return antes[:inicio], antes[inicio:].rstrip("\n"), historia[corte:].rstrip("\n")


def aprobar(texto):
    """Lección aprobada: la página la repasa y la GPU la aprende."""
    anotar(MIS_TEXTOS, texto + "\n\n")
    estado["lecciones"] += 1
    if APRENDER:
        try:
            por_aprender.put_nowait((texto, PASOS_PREMIO))
        except queue.Full:
            pass


def lección(texto, tipo):
    """Lo tuyo (con la llave de admin) se aprende de una vez; lo de la gente
    espera a que lo revises en el tablero (/admin)."""
    if tablero.es_admin():
        aprobar(texto)
    else:
        tablero.poner_pendiente(texto, tipo)


def contestar_examen(pregunta):
    """Para el examen: Jarvis contesta solo con su cerebro (sin investigar,
    sin libreta) y NO aprende nada de esto."""
    with candado:
        texto = responder(modelo, tok, f"Tú: {pregunta}\n", SALTOS, 0.2)
    # En el examen basta la primera oración: lo demás suele ser relleno.
    m = re.match(r"(.+?[.!?])(\s|$)", texto)
    return m.group(1) if m else texto


tablero.conectar(app, CARPETA, libreta, estado, aprobar, contestar_examen)


@app.post("/premiar")
def premiar():
    """👍: repasa más la última respuesta para que la repita."""
    quien = str((request.get_json(silent=True) or {}).get("quien",
                                                         "anonimo"))[:64]
    vuelta = ultima_vuelta(quien)
    if vuelta:
        lección(f"{vuelta[1]}\n{vuelta[2]}", "premio")
    return jsonify(ok=bool(vuelta))


@app.post("/corregir")
def corregir():
    """✏️: cambia la respuesta mala por la buena y la aprende."""
    datos = request.get_json(silent=True) or {}
    quien = str(datos.get("quien", "anonimo"))[:64]
    correcta = " ".join(str(datos.get("texto", "")).split())[:MAX_TEXTO]
    vuelta = ultima_vuelta(quien)
    if not vuelta or not correcta:
        return jsonify(ok=False)
    antes, pregunta, _ = vuelta
    buena = f"{pregunta}\nJarvis: {correcta}"
    with candado:
        historias[quien] = antes + buena + "\n"
    lección(buena, "correccion")
    return jsonify(ok=True)


@app.post("/ensenar")
def ensenar():
    """📚: alguien le enseña una pregunta con su respuesta, sin platicar."""
    datos = request.get_json(silent=True) or {}
    pregunta = " ".join(str(datos.get("pregunta", "")).split())[:MAX_TEXTO]
    respuesta = " ".join(str(datos.get("respuesta", "")).split())[:MAX_TEXTO]
    if not pregunta or not respuesta:
        return jsonify(ok=False)
    lección(f"Tú: {pregunta}\nJarvis: {respuesta}", "ensenanza")
    return jsonify(ok=True)


@app.post("/nuevo")
def nuevo():
    quien = str((request.get_json(silent=True) or {}).get("quien",
                                                         "anonimo"))[:64]
    with candado:
        cerrar(quien)
        if APRENDER and estado["sin_guardar"]:
            guardar()
    return jsonify(ok=True)


if __name__ == "__main__":
    if APRENDER:
        threading.Thread(target=maestro, daemon=True).start()
    print(f"🎙️ Abre en Chrome: http://localhost:{os.environ.get('PORT', 5000)}")
    try:
        app.run(host=HOST, port=int(os.environ.get("PORT", 5000)),
                threaded=True)
    finally:
        with candado:
            for q in list(historias):
                cerrar(q)
            if APRENDER:
                guardar()
                print(f"💾 Jarvis guardado en {RUTA_BEBE}")
