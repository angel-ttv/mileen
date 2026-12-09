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

from herramientas import estilo, usar as usar_herramienta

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
# Lo último que investigó para cada persona (para entender un "no" o un "sí").
ultima_busqueda = {}
_POR_QUE = re.compile(r"(?i)\bpor\s*qu[eé]\s+(me\s+)?(dices|dijiste|pones|pusiste|"
                      r"escribes|escribiste|afirmas)\b")
# Debajo de esta confianza (0 a 1), Jarvis dice que no sabe en vez de
# inventar. 0 = apagado (solo se anota en el log para calibrarlo).
CONFIANZA_MIN = float(os.environ.get("JARVIS_CONFIANZA", 0))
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
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover, interactive-widget=resizes-content">
<title>Jarvis</title>
<link rel="manifest" href="/manifest.json">
<meta name="theme-color" content="#070a10">
<link rel="icon" href="/estatico/icono-192.png">
<link rel="apple-touch-icon" href="/estatico/icono-192.png">
<style>
  :root{--fondo:#070a10;--panel:#0f141d;--panel2:#141b26;--borde:#1e2633;--texto:#e8eef6;--suave:#8592a6;
        --cian:#38bdf8;--azul:#0ea5e9;--hondo:#0369a1}
  *{box-sizing:border-box}
  html,body{height:100%}
  body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--texto);
       background:radial-gradient(1200px 600px at 50% -200px,#0c2a40 0%,var(--fondo) 60%);
       display:flex;flex-direction:column;height:100dvh;overflow:hidden}
  button,input,select{font:inherit;color:inherit}
  /* Arriba */
  header{display:flex;align-items:center;gap:10px;padding:12px 14px;padding-top:max(12px,env(safe-area-inset-top));
         border-bottom:1px solid var(--borde);background:#070a10cc;backdrop-filter:blur(10px)}
  .orbe{width:34px;height:34px;border-radius:50%;flex:none;
        background:radial-gradient(circle at 35% 30%,#bae6fd,var(--cian) 35%,var(--hondo) 75%);
        box-shadow:0 0 18px #38bdf866}
  .orbe.pensando{animation:latir 1.2s ease-in-out infinite}
  @keyframes latir{50%{box-shadow:0 0 34px #38bdf8cc;transform:scale(1.06)}}
  .nombre{font-weight:650;letter-spacing:.18em;font-size:15px}
  .sub{font-size:12px;color:var(--suave)}
  .icono{width:40px;height:40px;border-radius:12px;border:1px solid var(--borde);background:var(--panel);
         cursor:pointer;font-size:18px;display:grid;place-items:center;flex:none}
  .icono:active{transform:scale(.94)}
  /* Menú que se desliza */
  #velo{position:fixed;inset:0;background:#000a;opacity:0;pointer-events:none;transition:opacity .25s;z-index:10}
  #velo.ver{opacity:1;pointer-events:auto}
  #menu{position:fixed;top:0;bottom:0;left:0;width:min(310px,84vw);background:var(--panel);border-right:1px solid var(--borde);
        transform:translateX(-102%);transition:transform .28s cubic-bezier(.2,.8,.2,1);z-index:11;display:flex;flex-direction:column;
        padding:max(14px,env(safe-area-inset-top)) 12px max(14px,env(safe-area-inset-bottom))}
  #menu.ver{transform:none}
  .marca{display:flex;align-items:center;gap:10px;padding:4px 6px 14px}
  .opcion{display:flex;align-items:center;gap:12px;width:100%;padding:11px 12px;border:none;background:none;
          border-radius:12px;cursor:pointer;text-align:left;font-size:15px;text-decoration:none}
  .opcion:hover,.opcion.activa{background:var(--panel2)}
  a.opcion{color:var(--texto)}
  .opcion.grande{background:linear-gradient(135deg,#0c4a6e,#0b2a40);border:1px solid #1e4a66;margin-bottom:8px}
  #historial{flex:1;overflow-y:auto;margin:4px 0;border-top:1px solid var(--borde);border-bottom:1px solid var(--borde);padding:6px 0}
  .grupo{font-size:11px;color:var(--suave);text-transform:uppercase;letter-spacing:.08em;padding:10px 12px 4px}
  .chatitem{display:flex;align-items:center}
  .chatitem .opcion{font-size:14px;padding:9px 12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;display:block}
  .chatitem .quitar{border:none;background:none;color:var(--suave);cursor:pointer;padding:8px;opacity:.6}
  .vacio{color:var(--suave);font-size:13px;padding:10px 12px}
  /* Ajustes */
  #ajustes{position:fixed;inset:auto 0 0 0;max-height:88dvh;overflow-y:auto;background:var(--panel);border-top:1px solid var(--borde);
           border-radius:22px 22px 0 0;transform:translateY(105%);transition:transform .28s cubic-bezier(.2,.8,.2,1);z-index:12;
           padding:16px 18px max(18px,env(safe-area-inset-bottom))}
  #ajustes.ver{transform:none}
  @media(min-width:700px){#ajustes{left:50%;right:auto;width:560px;margin-left:-280px}}
  .agarre{width:42px;height:5px;border-radius:9px;background:#2a3445;margin:0 auto 12px}
  #ajustes h3{margin:0 0 4px;font-size:18px}
  .nota{color:var(--suave);font-size:12.5px;margin:0 0 14px;line-height:1.4}
  .campo{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px 0;border-bottom:1px solid var(--borde)}
  .campo b{font-weight:550;font-size:15px;display:block}
  .campo small{color:var(--suave);font-size:12px}
  .campo input[type=text]{width:150px;padding:9px 11px;border-radius:10px;border:1px solid var(--borde);background:var(--fondo)}
  .segmento{display:flex;background:var(--fondo);border:1px solid var(--borde);border-radius:11px;padding:3px;flex:none}
  .segmento button{border:none;background:none;padding:7px 11px;border-radius:8px;cursor:pointer;font-size:13.5px;color:var(--suave)}
  .segmento button.si{background:var(--panel2);color:var(--texto);box-shadow:0 0 0 1px #2b5d7d}
  .switch{width:50px;height:30px;border-radius:99px;border:none;background:#2a3445;position:relative;cursor:pointer;flex:none;transition:background .2s}
  .switch::after{content:"";position:absolute;top:3px;left:3px;width:24px;height:24px;border-radius:50%;background:#fff;transition:transform .2s}
  .switch.si{background:var(--azul)}.switch.si::after{transform:translateX(20px)}
  input[type=range]{width:130px;accent-color:var(--cian)}
  .peligro{margin-top:16px;width:100%;padding:11px;border-radius:12px;border:1px solid #5b1f1f;background:#2a0f0f;color:#fca5a5;cursor:pointer}
  .listo{margin-top:10px;width:100%;padding:12px;border-radius:12px;border:none;background:linear-gradient(135deg,var(--cian),var(--hondo));color:#fff;cursor:pointer;font-weight:600}
  /* Plática */
  main{flex:1;overflow-y:auto;padding:18px 14px 8px}
  #chat{max-width:720px;margin:0 auto;display:flex;flex-direction:column;gap:14px}
  .fila{display:flex;gap:10px;align-items:flex-end;animation:entrar .25s ease-out}
  @keyframes entrar{from{opacity:0;transform:translateY(6px)}}
  .fila.tu{justify-content:flex-end}
  .fila .orbe{width:26px;height:26px;box-shadow:0 0 10px #38bdf855}
  .msg{padding:11px 15px;border-radius:18px;max-width:82%;line-height:1.45;font-size:15.5px;white-space:pre-wrap;overflow-wrap:anywhere}
  .tu .msg{background:linear-gradient(135deg,var(--azul),var(--hondo));border-bottom-right-radius:6px}
  .jarvis .msg{background:var(--panel);border:1px solid var(--borde);border-bottom-left-radius:6px}
  .fuente{display:inline-flex;align-items:center;gap:6px;margin-top:8px;font-size:12px;color:var(--suave);
          border:1px solid var(--borde);border-radius:999px;padding:3px 10px;white-space:nowrap}
  .fuente a{color:#7dd3fc;text-decoration:none}
  .botones{display:flex;gap:6px;margin-top:8px;flex-wrap:wrap}
  .botones button{border:1px solid var(--borde);background:#0a0e15;border-radius:999px;padding:4px 11px;cursor:pointer;font-size:13px;color:var(--suave)}
  .puntos span{display:inline-block;width:7px;height:7px;margin:0 2px;border-radius:50%;background:var(--suave);animation:brinco 1s infinite}
  .puntos span:nth-child(2){animation-delay:.15s}.puntos span:nth-child(3){animation-delay:.3s}
  @keyframes brinco{0%,60%,100%{opacity:.3;transform:none}30%{opacity:1;transform:translateY(-4px)}}
  /* Bienvenida */
  #hola{max-width:720px;margin:5vh auto 0;text-align:center;padding:0 8px}
  #hola .orbe{width:86px;height:86px;margin:0 auto 18px;box-shadow:0 0 60px #38bdf866;animation:latir 3s ease-in-out infinite}
  #hola h2{margin:0 0 6px;font-size:24px;font-weight:650}
  #hola p{margin:0 0 20px;color:var(--suave);font-size:14px}
  .ideas{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px}
  .ideas button{text-align:left;padding:12px 14px;border-radius:14px;border:1px solid var(--borde);background:var(--panel);cursor:pointer;font-size:14px}
  .ideas small{display:block;color:var(--suave);font-size:12px;margin-top:2px}
  /* Abajo */
  footer{padding:8px 12px;padding-bottom:max(10px,env(safe-area-inset-bottom))}
  #estado{max-width:720px;margin:0 auto 6px;font-size:12px;color:var(--suave);min-height:16px;text-align:center}
  form{max-width:720px;margin:0 auto;display:flex;align-items:flex-end;gap:6px;padding:6px;border:1px solid var(--borde);border-radius:22px;background:var(--panel)}
  form:focus-within{border-color:#2b5d7d;box-shadow:0 0 0 3px #38bdf81a}
  textarea{flex:1;min-width:0;resize:none;border:none;outline:none;background:transparent;color:var(--texto);font:inherit;font-size:16px;padding:9px 8px;max-height:140px;line-height:1.35}
  .boton{width:40px;height:40px;border-radius:50%;border:none;cursor:pointer;flex:none;display:grid;place-items:center;font-size:17px;background:transparent}
  #buscar.activo{background:#0c4a6e;box-shadow:inset 0 0 0 1px var(--cian)}
  #mic.oyendo{background:#7f1d1d;animation:latir 1s infinite}
  #enviar{background:linear-gradient(135deg,var(--cian),var(--hondo));color:#fff}
  #enviar:disabled{opacity:.35}
  .aviso{max-width:720px;margin:6px auto 0;font-size:11px;color:#5b6678;text-align:center}
  #toast{position:fixed;left:50%;top:74px;transform:translateX(-50%);background:#0f2a3c;border:1px solid #1e4a66;z-index:20;
         padding:8px 14px;border-radius:12px;font-size:13px;opacity:0;transition:opacity .2s;pointer-events:none;max-width:90vw;text-align:center}
  #toast.ver{opacity:1}
</style></head><body>
<header>
  <button class="icono" id="abrirMenu" title="Menú">☰</button>
  <div class="orbe" id="orbe"></div>
  <div style="min-width:0"><div class="nombre">JARVIS</div><div class="sub" id="lecciones">IA hecha desde cero en México</div></div>
  <button class="icono" id="nuevoArriba" title="Nueva plática" style="margin-left:auto">✨</button>
</header>

<div id="velo"></div>
<nav id="menu">
  <div class="marca"><div class="orbe"></div><div><div class="nombre">JARVIS</div><div class="sub">Tu IA en español</div></div></div>
  <button class="opcion grande" id="nuevo">✨ Nueva plática</button>
  <div id="historial"></div>
  <button class="opcion" id="ensenar">📚 Enséñale algo</button>
  <button class="opcion" id="instalar" style="display:none">📲 Instalar app</button>
  <a class="opcion" id="donar" target="_blank" rel="noopener" style="display:none">💛 Apoyar a Jarvis</a>
  <button class="opcion" id="abrirAjustes">⚙️ Ajustes</button>
</nav>

<section id="ajustes">
  <div class="agarre"></div>
  <h3>⚙️ Ajustes</h3>
  <p class="nota">Cambian cómo te contesta Jarvis. Se guardan solo en este celular.</p>
  <div class="campo"><div><b>Tu nombre</b><small>Para saludarte</small></div><input type="text" id="aNombre" maxlength="30" placeholder="Ej. Ángel"></div>
  <div class="campo"><div><b>Tono</b><small>Cómo te habla</small></div>
    <div class="segmento" data-clave="tono"><button data-v="casual">😎 Casual</button><button data-v="formal">👔 Formal</button></div></div>
  <div class="campo"><div><b>Respuestas</b><small>Cortas = una sola frase</small></div>
    <div class="segmento" data-clave="largo"><button data-v="corto">Cortas</button><button data-v="completo">Completas</button></div></div>
  <div class="campo"><div><b>Emojis</b><small>Que use caritas 🙂</small></div><button class="switch" data-clave="emojis"></button></div>
  <div class="campo"><div><b>🔊 Leer en voz alta</b><small>Jarvis dice sus respuestas</small></div><button class="switch" data-clave="voz"></button></div>
  <div class="campo"><div><b>Velocidad de la voz</b><small id="velTxt">1.0×</small></div><input type="range" id="aVel" min="0.7" max="1.5" step="0.1"></div>
  <div class="campo"><div><b>📍 Ubicación</b><small>Para «¿dónde estoy?» y el clima. No se guarda ni se aprende.</small></div><button class="switch" data-clave="ubicacion"></button></div>
  <button class="peligro" id="borrarTodo">🗑️ Borrar todas mis pláticas</button>
  <button class="listo" id="cerrarAjustes">Listo</button>
</section>

<main id="main">
  <div id="hola">
    <div class="orbe"></div>
    <h2 id="saludo">Hola, soy Jarvis</h2>
    <p>Pregúntame lo que quieras. Si no lo sé, lo investigo.</p>
    <div class="ideas">
      <button data-q="¿Cuál es la capital de Japón?">¿Cuál es la capital de Japón?<small>Datos rápidos</small></button>
      <button data-q="¿Va a llover hoy?">¿Va a llover hoy?<small>Clima</small></button>
      <button data-q="¿Cuánto es 15% de 1,200?">¿Cuánto es 15% de 1,200?<small>Calculadora</small></button>
      <button data-q="¿Qué es la fotosíntesis?">¿Qué es la fotosíntesis?<small>Ciencia</small></button>
    </div>
  </div>
  <div id="chat"></div>
</main>
<footer>
  <div id="estado"></div>
  <form id="f">
    <button type="button" class="boton" id="buscar" title="Investigar en internet">🔍</button>
    <textarea id="t" rows="1" placeholder="Escríbele a Jarvis…" enterkeyhint="send"></textarea>
    <button type="button" class="boton" id="mic" title="Hablar">🎙️</button>
    <button class="boton" id="enviar" title="Enviar" disabled>➤</button>
  </form>
  <div class="aviso">Jarvis todavía está aprendiendo y puede equivocarse. Aprende de lo que le dices: no compartas datos personales.</div>
</footer>
<div id="toast"></div>
<script>
const $=id=>document.getElementById(id);
function leer(k,d){try{const v=localStorage.getItem(k);return v==null?d:JSON.parse(v);}catch(e){return d;}}
function guardar(k,v){try{localStorage.setItem(k,JSON.stringify(v));}catch(e){}}
let base=null;try{base=localStorage.getItem('jarvis_quien');}catch(e){}
if(!base){base=Math.random().toString(36).slice(2)+Date.now().toString(36);try{localStorage.setItem('jarvis_quien',base);}catch(e){}}
const ajustes=Object.assign({nombre:'',tono:'casual',largo:'completo',emojis:true,voz:true,velocidad:1,ubicacion:false},leer('jarvis_ajustes',{}));
let chats=leer('jarvis_chats',[]),actual=null;
const chat=$('chat'),main=$('main'),estado=$('estado'),mic=$('mic'),t=$('t'),orbe=$('orbe');
let investigarSig=false,ocupado=false,coords=null;

function avisar(txt){const x=$('toast');x.textContent=txt;x.classList.add('ver');clearTimeout(avisar.r);avisar.r=setTimeout(()=>x.classList.remove('ver'),2800);}
function abajo(){main.scrollTop=main.scrollHeight;}
function quien(){return (base+'-'+(actual?actual.id:'x')).slice(0,64);}
function post(ruta,datos){return fetch(ruta+location.search,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(datos)});}

/* ---------- Historial (solo en este celular) ---------- */
function guardarChats(){chats=chats.slice(0,60);guardar('jarvis_chats',chats);}
function chatNuevo(){actual=null;chat.innerHTML='';$('hola').style.display='';pintarHistorial();}
function asegurarChat(primerTexto){if(actual)return;
  actual={id:Date.now().toString(36),titulo:primerTexto.slice(0,48),t:Date.now(),m:[]};chats.unshift(actual);guardarChats();pintarHistorial();}
function anotarMsg(rol,txt,fuente,libreta,herr){if(!actual)return;actual.m.push([rol,txt,fuente||null,!!libreta,herr||null]);actual.t=Date.now();
  chats=[actual].concat(chats.filter(c=>c.id!==actual.id));guardarChats();}
function grupoDe(ts){const d=new Date(ts),h=new Date();h.setHours(0,0,0,0);
  if(d>=h)return 'Hoy';if(d>=h-864e5)return 'Ayer';if(d>=h-6*864e5)return 'Esta semana';return 'Antes';}
function pintarHistorial(){const h=$('historial');h.innerHTML='';
  if(!chats.length){h.append(el('div','Aquí aparecen tus pláticas','vacio'));return;}
  let g=null;chats.forEach(c=>{const gg=grupoDe(c.t);if(gg!==g){g=gg;h.append(el('div',g,'grupo'));}
    const fila=el('div',null,'chatitem');const b=el('button',c.titulo||'Plática','opcion'+(actual&&actual.id===c.id?' activa':''));
    b.onclick=()=>{abrirChat(c.id);cerrarMenu();};
    const q=el('button','✕','quitar');q.title='Borrar';q.onclick=e=>{e.stopPropagation();if(!confirm('¿Borrar esta plática?'))return;
      chats=chats.filter(x=>x.id!==c.id);guardarChats();if(actual&&actual.id===c.id)chatNuevo();else pintarHistorial();};
    fila.append(b,q);h.append(fila);});}
function abrirChat(id){const c=chats.find(x=>x.id===id);if(!c)return;actual=c;chat.innerHTML='';
  c.m.forEach(([rol,txt,f,l])=>burbuja(txt,rol,f,l,true));pintarHistorial();abajo();}

/* ---------- Mensajes ---------- */
function el(tag,txt,clase){const e=document.createElement(tag);if(txt!=null)e.textContent=txt;if(clase)e.className=clase;return e;}
function fila(rol){$('hola').style.display='none';const f=el('div',null,'fila '+rol);
  if(rol==='jarvis')f.append(el('div',null,'orbe'));const m=el('div',null,'msg');f.append(m);chat.append(f);return m;}
function burbuja(txt,rol,fuente,deLibreta,viejo){const m=fila(rol);m.textContent=txt;
  if(fuente){const s=el('div');const f=el('span',null,'fuente');
    f.append(deLibreta?'📒 Ya lo sabía ·':'🔎 Fuente ·');const a=el('a');a.href=fuente;a.target='_blank';a.rel='noopener';
    try{a.textContent=new URL(fuente).hostname.replace('www.','');}catch(e){a.textContent='fuente';}f.append(a);s.append(f);m.append(s);}
  if(rol==='jarvis'&&txt&&txt!=='…'){const b=el('div',null,'botones');
    const copiar=el('button','📋');copiar.title='Copiar';copiar.onclick=()=>{try{navigator.clipboard.writeText(txt);avisar('📋 Copiado');}catch(e){}};
    const compartir=el('button','📤');compartir.title='Compartir';compartir.onclick=()=>{const u=location.origin+'/';
      const texto='Jarvis (IA hecha desde cero en México) dice: «'+txt+'»';
      if(navigator.share)navigator.share({text:texto,url:u}).catch(()=>{});else{try{navigator.clipboard.writeText(texto+' '+u);avisar('📋 Copiado para compartir');}catch(e){}}};
    if(!viejo){document.querySelectorAll('.botones .aprende').forEach(x=>x.remove());
      const bien=el('button','👍','aprende');bien.title='Bien';const asi=el('button','✏️ Corregir','aprende');
      bien.onclick=async()=>{b.querySelectorAll('.aprende').forEach(x=>x.remove());avisar('⭐ ¡Premiado! Va a repetir más eso.');await post('/premiar',{quien:quien()});};
      asi.onclick=async()=>{const c=prompt('¿Qué debió contestar Jarvis?');if(!c||!c.trim())return;b.querySelectorAll('.aprende').forEach(x=>x.remove());
        m.firstChild.textContent=c.trim();avisar('✏️ Corregido: va a aprender la respuesta buena.');await post('/corregir',{quien:quien(),texto:c});};
      b.append(bien,asi);}
    b.append(copiar,compartir);m.append(b);}
  abajo();return m;}
function decir(txt){if(!ajustes.voz)return;try{speechSynthesis.cancel();const u=new SpeechSynthesisUtterance(txt.replace(/[\\u{1F300}-\\u{1FAFF}☀-➿]/gu,''));
  u.lang='es-MX';u.rate=ajustes.velocidad||1;const v=speechSynthesis.getVoices().find(v=>v.lang.startsWith('es'));if(v)u.voice=v;speechSynthesis.speak(u);}catch(e){}}
function contexto(){const c={hora:(()=>{const d=new Date(),o=-d.getTimezoneOffset(),s=o>=0?'+':'-',p=n=>String(Math.floor(Math.abs(n))).padStart(2,'0');
  return d.getFullYear()+'-'+p(d.getMonth()+1)+'-'+p(d.getDate())+'T'+p(d.getHours())+':'+p(d.getMinutes())+':'+p(d.getSeconds())+s+p(o/60)+':'+p(o%60);})()};
  if(ajustes.ubicacion&&coords){c.lat=coords[0];c.lon=coords[1];}return c;}
/* Lo último de la plática (sin hora/ubicación/clima): así Jarvis recuerda aunque el servidor se reinicie. */
function previos(){const m=actual?actual.m:[],out=[];for(let i=0;i<m.length;i++){if(m[i][4]||(m[i][0]==='tu'&&m[i+1]&&m[i+1][4]))continue;out.push([m[i][0],m[i][1]]);}return out.slice(-10);}
async function enviar(txt,investigar){txt=(txt||'').trim();if(!txt||ocupado)return;ocupado=true;
  asegurarChat(txt);const antes=previos();burbuja(txt,'tu',null,null,true);anotarMsg('tu',txt);t.value='';crecer();
  const espera=fila('jarvis');espera.innerHTML='<span class="puntos"><span></span><span></span><span></span></span>';abajo();
  orbe.classList.add('pensando');estado.textContent=investigar?'🔎 Investigando…':'';
  try{const r=await post('/hablar',{texto:txt,quien:quien(),investigar:!!investigar,contexto:contexto(),previos:antes,
      ajustes:{nombre:ajustes.nombre,tono:ajustes.tono,largo:ajustes.largo,emojis:ajustes.emojis}});const j=await r.json();
    espera.parentNode.remove();const resp=j.respuesta||'…';burbuja(resp,'jarvis',j.fuente,j.libreta);anotarMsg('jarvis',resp,j.fuente,j.libreta,j.herramienta);decir(resp);estado.textContent='';}
  catch(e){espera.parentNode.remove();estado.textContent='No pude hablar con Jarvis. Intenta otra vez en un momento.';}
  orbe.classList.remove('pensando');ocupado=false;
  investigarSig=false;$('buscar').classList.remove('activo');t.placeholder='Escríbele a Jarvis…';}
function crecer(){t.style.height='auto';t.style.height=Math.min(t.scrollHeight,140)+'px';$('enviar').disabled=!t.value.trim();}
t.addEventListener('input',crecer);
t.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey&&!('ontouchstart' in window)){e.preventDefault();enviar(t.value,investigarSig);}});
$('f').onsubmit=e=>{e.preventDefault();enviar(t.value,investigarSig);};
$('buscar').onclick=()=>{investigarSig=!investigarSig;$('buscar').classList.toggle('activo',investigarSig);
  t.placeholder=investigarSig?'¿Qué quieres que investigue?':'Escríbele a Jarvis…';t.focus();};
document.querySelectorAll('.ideas button').forEach(b=>b.onclick=()=>enviar(b.dataset.q));

/* ---------- Menú ---------- */
function abrirMenu(){pintarHistorial();$('menu').classList.add('ver');$('velo').classList.add('ver');}
function cerrarMenu(){$('menu').classList.remove('ver');if(!$('ajustes').classList.contains('ver'))$('velo').classList.remove('ver');}
$('abrirMenu').onclick=abrirMenu;
$('velo').onclick=()=>{cerrarMenu();cerrarAjustes();};
let toque=null;document.addEventListener('touchstart',e=>{toque=[e.touches[0].clientX,e.touches[0].clientY];},{passive:true});
document.addEventListener('touchend',e=>{if(!toque)return;const dx=e.changedTouches[0].clientX-toque[0],dy=Math.abs(e.changedTouches[0].clientY-toque[1]);
  if(dy<60){if(toque[0]<30&&dx>70)abrirMenu();else if(dx<-70&&$('menu').classList.contains('ver'))cerrarMenu();}toque=null;},{passive:true});
async function nueva(){if(actual)await post('/nuevo',{quien:quien()}).catch(()=>{});chatNuevo();cerrarMenu();}
$('nuevo').onclick=nueva;$('nuevoArriba').onclick=nueva;
$('ensenar').onclick=async()=>{cerrarMenu();
  const p=prompt('📚 ¿Qué le preguntarían a Jarvis? (ej. ¿Qué es un taller mecánico?)');if(!p||!p.trim())return;
  const r=prompt('¿Y qué debería contestar?');if(!r||!r.trim())return;
  try{const x=await post('/ensenar',{quien:quien(),pregunta:p,respuesta:r});const j=await x.json();
    avisar(j.ok?'📚 ¡Gracias! Lo revisan y Jarvis lo aprende.':'No se pudo guardar, intenta otra vez.');cargarEstado();}
  catch(e){avisar('No se pudo guardar, intenta otra vez.');}};
async function cargarEstado(){try{const r=await fetch('/estado'+location.search);const j=await r.json();
  $('lecciones').textContent='La gente le ha enseñado '+j.lecciones.toLocaleString('es-MX')+(j.lecciones===1?' cosa':' cosas');
  if(j.donar){const d=$('donar');d.href=j.donar;d.style.display='';}}catch(e){}}
cargarEstado();
let instalar=null;window.addEventListener('beforeinstallprompt',e=>{e.preventDefault();instalar=e;$('instalar').style.display='';});
$('instalar').onclick=async()=>{if(!instalar)return;instalar.prompt();await instalar.userChoice;instalar=null;$('instalar').style.display='none';};
if('serviceWorker' in navigator){navigator.serviceWorker.register('/sw.js').catch(()=>{});}

/* ---------- Ajustes ---------- */
function pintarAjustes(){$('aNombre').value=ajustes.nombre||'';$('aVel').value=ajustes.velocidad||1;$('velTxt').textContent=(+ajustes.velocidad||1).toFixed(1)+'×';
  document.querySelectorAll('.segmento').forEach(s=>s.querySelectorAll('button').forEach(b=>b.classList.toggle('si',ajustes[s.dataset.clave]===b.dataset.v)));
  document.querySelectorAll('.switch').forEach(s=>s.classList.toggle('si',!!ajustes[s.dataset.clave]));
  $('saludo').textContent=ajustes.nombre?'Hola, '+ajustes.nombre+'. Soy Jarvis':'Hola, soy Jarvis';}
function guardarAjustes(){guardar('jarvis_ajustes',ajustes);pintarAjustes();}
$('abrirAjustes').onclick=()=>{cerrarMenu();pintarAjustes();$('ajustes').classList.add('ver');$('velo').classList.add('ver');};
function cerrarAjustes(){$('ajustes').classList.remove('ver');if(!$('menu').classList.contains('ver'))$('velo').classList.remove('ver');}
$('cerrarAjustes').onclick=cerrarAjustes;
$('aNombre').oninput=e=>{ajustes.nombre=e.target.value.trim();guardarAjustes();};
$('aVel').oninput=e=>{ajustes.velocidad=+e.target.value;guardarAjustes();};
document.querySelectorAll('.segmento button').forEach(b=>b.onclick=()=>{ajustes[b.parentNode.dataset.clave]=b.dataset.v;guardarAjustes();});
document.querySelectorAll('.switch').forEach(s=>s.onclick=()=>{const k=s.dataset.clave;ajustes[k]=!ajustes[k];
  if(k==='voz'&&!ajustes.voz)try{speechSynthesis.cancel();}catch(e){}
  if(k==='ubicacion'&&ajustes.ubicacion)pedirUbicacion(true);if(k==='ubicacion'&&!ajustes.ubicacion)coords=null;guardarAjustes();});
$('borrarTodo').onclick=()=>{if(!confirm('¿Borrar todas tus pláticas de este celular?'))return;chats=[];guardarChats();chatNuevo();avisar('🗑️ Listo, se borraron');};
function pedirUbicacion(avisarUsuario){if(!navigator.geolocation){if(avisarUsuario)avisar('Este navegador no da ubicación');ajustes.ubicacion=false;guardarAjustes();return;}
  navigator.geolocation.getCurrentPosition(p=>{coords=[+p.coords.latitude.toFixed(3),+p.coords.longitude.toFixed(3)];if(avisarUsuario)avisar('📍 Ubicación lista');},
    ()=>{if(avisarUsuario){avisar('No me diste permiso de ubicación');ajustes.ubicacion=false;guardarAjustes();}},{maximumAge:600000,timeout:8000});}
if(ajustes.ubicacion){pedirUbicacion(false);setInterval(()=>pedirUbicacion(false),600000);}
pintarAjustes();pintarHistorial();

/* ---------- Voz ---------- */
const Rec=window.SpeechRecognition||window.webkitSpeechRecognition;
if(!Rec){mic.style.display='none';}
else{const rec=new Rec();rec.lang='es-MX';rec.interimResults=false;
  rec.onstart=()=>{mic.classList.add('oyendo');estado.textContent='Te escucho…';};
  rec.onend=()=>{mic.classList.remove('oyendo');if(estado.textContent==='Te escucho…')estado.textContent='';};
  rec.onerror=e=>{estado.textContent='No te escuché ('+e.error+')';};
  rec.onresult=e=>enviar(e.results[0][0].transcript,investigarSig);
  mic.onclick=()=>{try{speechSynthesis.cancel();}catch(x){}rec.start();};}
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
    """Anota la plática de una persona y la olvida (ya quedó en el archivo).
    Si la plática se recuperó del celular, solo anota lo nuevo (lo de antes ya
    se había anotado)."""
    historia = historias.pop(quien, "")
    ya = sembradas.pop(quien, 0)
    historia = historia[ya:] if ya <= len(historia) else historia
    if historia.strip():
        anotar(PLATICAS, historia + "\n")


# Memoria entre visitas: el celular guarda la plática y, si el servidor ya la
# olvidó (se reinició o pasó mucho tiempo), la manda para que Jarvis recuerde
# de qué hablaban. sembradas[quien] = cuántas letras vinieron del celular.
sembradas = {}
# Herramienta que se quedó esperando un dato: "¿de qué ciudad?" -> "Cancún".
esperando = {}


def _limpia_turno(texto):
    texto = " ".join(str(texto or "").split())[:600]
    return texto.replace("Tú:", "Tú -").replace("Jarvis:", "Jarvis -")


def recordar(quien, previos):
    """Siembra la plática que manda el celular si el servidor no la tiene."""
    if quien in historias or not isinstance(previos, list):
        return
    lineas = []
    for turno in previos[-10:]:
        if not (isinstance(turno, (list, tuple)) and len(turno) >= 2):
            continue
        rol, texto = turno[0], _limpia_turno(turno[1])
        if texto and rol in ("tu", "jarvis"):
            lineas.append(f"{'Tú' if rol == 'tu' else 'Jarvis'}: {texto}")
    if lineas:
        historia = ("\n".join(lineas) + "\n")[-6000:]
        historias[quien] = historia
        sembradas[quien] = len(historia)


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
    """Contesta y luego aplica los ajustes de la persona (tono, largo,
    emojis, su nombre). Los ajustes solo cambian lo que VE, no lo que Jarvis
    aprende."""
    datos = request.get_json(silent=True) or {}
    ajustes = datos.get("ajustes") if isinstance(datos.get("ajustes"), dict) else {}
    texto = str(datos.get("texto", "")).strip()[:MAX_TEXTO]
    quien = str(datos.get("quien", "anonimo"))[:64]
    recordar(quien, datos.get("previos"))
    # 🕐🧮📍🌤️ Herramientas: datos exactos del momento. No se guardan en la
    # plática ni se aprenden (la ubicación y la hora son de la persona).
    contexto = datos.get("contexto") if isinstance(datos.get("contexto"), dict) else {}
    usada = usar_herramienta(texto, contexto) if texto else None
    falta = esperando.pop(quien, None)
    if not usada and falta == "ciudad" and texto and len(texto.split()) <= 4:
        # Jarvis preguntó "¿de qué ciudad?" y le contestaron "Cancún".
        ciudad = texto.strip(" ¿?¡!.").title() if texto.islower() else texto.strip(" ¿?¡!.")
        usada = usar_herramienta(f"clima en {ciudad}", contexto)
    if usada and usada.get("falta"):
        esperando[quien] = usada["falta"]
    if usada:
        return jsonify(respuesta=estilo(usada["respuesta"], ajustes),
                       fuente=usada["fuente"], herramienta=usada["herramienta"])
    resp = _hablar(datos)
    j = resp.get_json(silent=True) or {}
    if j.get("respuesta"):
        j["respuesta"] = estilo(j["respuesta"], ajustes)
    return jsonify(j)


def _hablar(datos):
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
    buscado = ultima_busqueda.pop(quien, None)  # lo último que investigó
    busco_tema = False
    corto = len(texto.split()) <= 3
    if INVESTIGAR and not pendiente and buscado and corto and es_no(texto):
        # "No" después de una búsqueda: encontró otra cosa. La borra de la
        # libreta (para no repetir el error) y que lo aclare.
        libreta.olvidar(buscado)
        return jsonify(respuesta=f"Perdón 😅, encontré otra cosa con «{buscado}». "
                                 "¿Me lo escribes con más detalle? "
                                 "(ej. «Iron Man de Marvel»)")
    if buscado and _POR_QUE.search(texto):
        # "¿Por qué me dices indígena?" después de una búsqueda: no es opinión
        # de Jarvis, es el resumen de la fuente.
        ultima_busqueda[quien] = buscado
        return jsonify(respuesta="Eso no lo digo yo: es lo que dice el resumen de la "
                                 "Wikipedia que encontré 🔎. Si crees que está mal, "
                                 "toca ✏️ Corregir y lo aprendo.")
    if INVESTIGAR and not pendiente and buscado and corto and es_si(texto):
        return jsonify(respuesta="¡Va! 🙂 ¿Qué más quieres saber?")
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
            busco_tema = not es_pregunta(texto) and not datos.get("investigar")
    if hallado:
        if len(ultima_busqueda) > 5000:
            ultima_busqueda.clear()
        ultima_busqueda[quien] = hallado.get("tema") or consulta
    if INVESTIGAR and busco_tema and not hallado:
        # Un tema suelto ("Tonistark") que no está en internet: mejor decirlo
        # que dejar que Jarvis invente.
        return jsonify(respuesta=f"No encontré nada sobre «{texto.strip()}» 🤔 "
                                 "¿Lo escribes de otra forma?")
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
            confianza = getattr(modelo, "confianza", None)
            if confianza is not None:
                print(f"🎯 confianza {confianza:.2f} · {texto[:60]!r} -> {respuesta[:60]!r}",
                      flush=True)
                if confianza < CONFIANZA_MIN:
                    # Estaba adivinando: mejor decirlo que soltar algo sin sentido.
                    respuesta = ("Todavía no sé contestar eso bien 😅 ¿Me lo preguntas "
                                 "de otra forma? O enséñame con 📚 en el menú.")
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
