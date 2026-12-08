"""Mileen: tablero (dashboard) privado de Jarvis para Ángel.

Se abre en  https://TU-PAGINA/admin  con la llave de admin. La llave está en
el archivo admin_clave.txt de la carpeta de Jarvis (se crea sola la primera
vez y sale en el log de la página).

Qué hace:
  - Revisión: lo que la gente le enseña (👍, ✏️, 📚) queda PENDIENTE hasta
    que tú lo apruebes, lo corrijas o lo borres. Lo tuyo (con la llave puesta)
    se aprueba solo.
  - Libreta: ver y borrar temas que investigó mal.
  - Entrenamiento: si la máquina de la GPU está prendida, en qué paso va y
    el último error.
"""
import hmac
import json
import os
import re
import secrets
import subprocess
import threading
import time
import uuid

from flask import Blueprint, jsonify, make_response, request

import examen

tablero = Blueprint("tablero", __name__)
_candado = threading.Lock()
_ctx = {}           # lo llena conectar(): carpeta, libreta, estado, aprobar
COOKIE = "jarvis_admin"
CUBETA = os.environ.get("JARVIS_CUBETA", "gs://jarvis-cerebro-jarvis-516620")


def conectar(app, carpeta, libreta, estado, aprobar, contestar=None):
    """Une el tablero a la página. aprobar(texto) = que Jarvis lo aprenda.
    contestar(pregunta) = lo que Jarvis responde (para el examen)."""
    _ctx.update(carpeta=carpeta, libreta=libreta, estado=estado,
                aprobar=aprobar, contestar=contestar,
                pendientes=os.path.join(carpeta, "pendientes.jsonl"))
    ruta = os.path.join(carpeta, "admin_clave.txt")
    if not os.path.exists(ruta):
        os.makedirs(carpeta, exist_ok=True)
        with open(ruta, "w") as f:
            f.write(secrets.token_urlsafe(18))
    with open(ruta) as f:
        _ctx["clave"] = f.read().strip()
    print(f"🔑 Tablero: /admin?llave={_ctx['clave']}")
    estado["pendientes"] = len(_leer())
    app.register_blueprint(tablero)


def es_admin():
    llave = request.cookies.get(COOKIE) or request.args.get("llave") or ""
    return bool(_ctx.get("clave")) and hmac.compare_digest(llave, _ctx["clave"])


# ---------- pendientes ----------

def _leer():
    try:
        with open(_ctx["pendientes"], encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    except (OSError, ValueError):
        return []


def _escribir(lista):
    temporal = _ctx["pendientes"] + ".tmp"
    with open(temporal, "w", encoding="utf-8") as f:
        for p in lista:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    os.replace(temporal, _ctx["pendientes"])


def poner_pendiente(texto, tipo):
    """Algo que enseñó la gente: espera tu revisión."""
    with _candado:
        lista = _leer()
        lista.append({"id": uuid.uuid4().hex[:10], "texto": texto,
                      "tipo": tipo, "fecha": time.time()})
        _escribir(lista[-2000:])          # tope para que no crezca sin fin
        _ctx["estado"]["pendientes"] = len(lista[-2000:])


# ---------- entrenamiento (se pregunta a Google Cloud, cada 60 s) ----------

_gpu = {"cuando": 0, "datos": {}}


def _gcloud(*args):
    try:
        r = subprocess.run(["gcloud", *args], capture_output=True, text=True,
                           timeout=20)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


# Meta de inglés para la barra (~1,200 millones de tokens).
INGLES_META_MB = int(os.environ.get("JARVIS_INGLES_META_MB", 5000))


def info_gpu():
    if time.time() - _gpu["cuando"] < 60:
        return _gpu["datos"]
    maquina = _gcloud("compute", "instances", "list", "--filter=name=jarvis",
                      "--format=value(zone.basename(),status)")
    progreso = _gcloud("storage", "cat", f"{CUBETA}/jarvis/progreso.json")
    error = _gcloud("storage", "cat", f"{CUBETA}/ultimo_error.log")
    log = _gcloud("storage", "cat", f"{CUBETA}/entrenamiento.log")
    try:
        pasos = json.loads(progreso).get("pasos_hechos")
    except ValueError:
        pasos = None
    zona, _, status = maquina.partition("\t")
    lineas = [l for l in log.splitlines() if "error" in l.lower()
              and ("paso" in l or "prueba" in l)]
    try:
        ficha = json.loads(_gcloud("storage", "cat", f"{CUBETA}/jarvis/ficha.json"))
    except ValueError:
        ficha = {}
    # Lo que la ficha todavía no tenga, se saca del log.
    def ultimo(patron):
        hallados = re.findall(patron, log)
        return hallados[-1] if hallados else None
    numero = lambda t: int(t.replace(",", "")) if t else None
    ficha.setdefault("parametros", numero(ultimo(r"🧠 Jarvis: ([\d,]+) parámetros")))
    if "tokens" not in ficha:
        ficha["tokens"] = numero(ultimo(r"Tokenizador: \d+ piezas, ([\d,]+) tokens"))
        ficha["vocabulario"] = numero(ultimo(r"Tokenizador: (\d+) piezas"))
    if "letras" not in ficha:
        m = ultimo(r"Texto total: ([\d.]+) millones de letras")
        ficha["letras"] = int(float(m) * 1e6) if m else None
    m = ultimo(r"Llevas ([\d,]+) artículos de unos ([\d.]+) millones")
    if m:
        ficha["articulos"] = numero(m[0])
        ficha["articulos_total"] = int(float(m[1]) * 1e6)
    # Wikipedia: la cuenta del lector (el log de esta vuelta puede no traerla).
    try:
        wiki = json.loads(_gcloud("storage", "cat",
                                  f"{CUBETA}/jarvis/wikipedia_progreso.json"))
        ficha["articulos"] = max(wiki.get("vistos", 0), ficha.get("articulos") or 0)
        ficha.setdefault("articulos_total", 1_900_000)
    except ValueError:
        pass
    # Inglés: MB de texto en inglés que ya bajó (por leer + ya leído).
    mb_en = 0
    for donde in ("libros", "leidos"):     # por separado: si uno no existe, falla
        for linea in _gcloud("storage", "du", "-s",
                             f"{CUBETA}/jarvis/{donde}/web_en*").splitlines():
            partes = linea.split()
            if partes and partes[0].isdigit():
                mb_en += int(partes[0]) // 1_000_000
    ficha["ingles_mb"] = mb_en
    ficha["ingles_meta_mb"] = INGLES_META_MB
    ficha["pasos"] = pasos if pasos is not None else ficha.get("pasos")
    _gpu["datos"] = {
        "maquina": status or maquina,
        "zona": zona, "pasos": pasos, "ficha": ficha,
        "ultimo": lineas[-1].strip() if lineas else "",
        "error": "\n".join(error.splitlines()[-6:]) if error else ""}
    _gpu["cuando"] = time.time()
    return _gpu["datos"]


# ---------- rutas ----------

@tablero.get("/admin")
def admin():
    if not es_admin():
        return "🔒 Necesitas la llave: /admin?llave=…", 403
    r = make_response(PAGINA)
    if request.args.get("llave"):
        r.set_cookie(COOKIE, request.args["llave"], max_age=90 * 86400,
                     httponly=True, samesite="Lax")
    return r


@tablero.get("/admin/datos")
def datos():
    if not es_admin():
        return jsonify(error="sin llave"), 403
    libreta = _ctx["libreta"]
    temas = sorted(libreta.temas.items(), key=lambda kv: -kv[1].get("fecha", 0))
    return jsonify(estado=_ctx["estado"], pendientes=_leer()[::-1][:200],
                   libreta=[{"tema": k, **v} for k, v in temas[:300]],
                   total_libreta=len(libreta), gpu=info_gpu())


@tablero.post("/admin/revisar")
def revisar():
    """{id, accion: aprobar|borrar, texto?: corrección}"""
    if not es_admin():
        return jsonify(ok=False), 403
    d = request.get_json(silent=True) or {}
    with _candado:
        lista = _leer()
        p = next((x for x in lista if x["id"] == d.get("id")), None)
        if not p:
            return jsonify(ok=False)
        lista.remove(p)
        _escribir(lista)
        _ctx["estado"]["pendientes"] = len(lista)
    if d.get("accion") == "aprobar":
        texto = str(d.get("texto") or p["texto"]).strip()
        if texto:
            _ctx["aprobar"](texto)
    return jsonify(ok=True)


@tablero.post("/admin/borrar_tema")
def borrar_tema():
    if not es_admin():
        return jsonify(ok=False), 403
    libreta = _ctx["libreta"]
    tema = (request.get_json(silent=True) or {}).get("tema", "")
    with libreta.candado:
        ok = libreta.temas.pop(tema, None) is not None
    if ok:
        libreta.guardar()
    return jsonify(ok=ok)


# ---------- examen diario ----------

_examen = {"corriendo": False, "avance": 0, "total": 0}


def _ruta(nombre):
    return os.path.join(_ctx["carpeta"], nombre)


def _historia_examenes():
    try:
        with open(_ruta("examenes.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


def _correr_examen(fijas, hoy):
    preguntas = [(p, r, "fija") for p, r in fijas] + \
                [(p, r, "hoy") for p, r in hoy]
    _examen.update(corriendo=True, avance=0, total=len(preguntas))
    detalle = []
    try:
        for p, r, tipo in preguntas:
            try:
                dijo = _ctx["contestar"](p)
            except Exception as e:  # noqa: BLE001
                dijo = f"(error: {e})"
            detalle.append({"pregunta": p, "correcta": r, "jarvis": dijo,
                            "bien": examen.calificar(dijo, r), "tipo": tipo})
            _examen["avance"] += 1
        cuenta = lambda t: [d for d in detalle if d["tipo"] == t]
        bien = lambda ds: sum(d["bien"] for d in ds)
        resultado = {"fecha": int(time.time()),
                     "fijas": [bien(cuenta("fija")), len(cuenta("fija"))],
                     "hoy": [bien(cuenta("hoy")), len(cuenta("hoy"))],
                     "total": [bien(detalle), len(detalle)],
                     "pasos": (_gpu.get("datos") or {}).get("pasos")}
        historia = _historia_examenes()
        historia.append(resultado)
        with open(_ruta("examenes.json.tmp"), "w", encoding="utf-8") as f:
            json.dump(historia[-365:], f, ensure_ascii=False)
        os.replace(_ruta("examenes.json.tmp"), _ruta("examenes.json"))
        with open(_ruta("examen_ultimo.json"), "w", encoding="utf-8") as f:
            json.dump(detalle, f, ensure_ascii=False)
    finally:
        _examen["corriendo"] = False


@tablero.post("/admin/examen")
def examinar():
    if not es_admin():
        return jsonify(ok=False, error="sin llave"), 403
    if not _ctx.get("contestar"):
        return jsonify(ok=False, error="esta página no puede examinar")
    if _examen["corriendo"]:
        return jsonify(ok=False, error="ya hay un examen corriendo")
    d = request.get_json(silent=True) or {}
    if "fijas" in d:          # se guardan para los siguientes días
        with open(_ruta("examen_fijo.txt"), "w", encoding="utf-8") as f:
            f.write(str(d["fijas"]))
    try:
        fijas = examen.leer_preguntas(open(_ruta("examen_fijo.txt"),
                                           encoding="utf-8").read())
    except OSError:
        fijas = []
    hoy = examen.leer_preguntas(str(d.get("hoy", "")))
    if not fijas and not hoy:
        return jsonify(ok=False, error="no entendí ninguna pregunta "
                       "(usa P: … / R: … o pregunta | respuesta)")
    threading.Thread(target=_correr_examen, args=(fijas, hoy),
                     daemon=True).start()
    return jsonify(ok=True, total=len(fijas) + len(hoy))


@tablero.get("/admin/examen")
def ver_examen():
    if not es_admin():
        return jsonify(error="sin llave"), 403
    try:
        fijas = open(_ruta("examen_fijo.txt"), encoding="utf-8").read()
    except OSError:
        fijas = ""
    try:
        ultimo = json.load(open(_ruta("examen_ultimo.json"), encoding="utf-8"))
    except (OSError, ValueError):
        ultimo = []
    return jsonify(estado=_examen, fijas=fijas, ultimo=ultimo,
                   historia=_historia_examenes()[-60:])


PAGINA = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tablero de Jarvis</title>
<style>
 body{margin:0;font-family:system-ui,sans-serif;background:#0b0f17;color:#e6edf3}
 main{max-width:900px;margin:auto;padding:16px}
 h1{font-size:22px;letter-spacing:.1em} h2{font-size:16px;margin:0 0 10px}
 .fila{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:14px}
 .num{background:#161b22;border:1px solid #30363d;border-radius:12px;padding:12px}
 .num b{display:block;font-size:24px} .num span{color:#8b98a9;font-size:13px}
 section{background:#161b22;border:1px solid #30363d;border-radius:12px;padding:14px;margin-bottom:14px}
 .item{border-top:1px solid #30363d;padding:10px 0}
 .item pre,textarea{white-space:pre-wrap;font:14px system-ui;margin:4px 0;background:#0d1117;
   color:#e6edf3;border:1px solid #30363d;border-radius:8px;padding:8px;width:100%;box-sizing:border-box}
 .meta{color:#8b98a9;font-size:12px}
 button{border:1px solid #30363d;background:#0d1117;color:#e6edf3;border-radius:8px;padding:6px 10px;cursor:pointer;margin-right:6px}
 .ok{background:#238636;border-color:#238636} .no{background:#da3633;border-color:#da3633}
 .datos{display:grid;grid-template-columns:1fr auto;gap:6px 12px;font-size:14px}
 .datos span:nth-child(odd){color:#8b98a9} .datos span:nth-child(even){text-align:right;font-weight:600}
 .barra{height:8px;background:#0d1117;border-radius:6px;overflow:hidden;margin:4px 0 10px}
 .barra div{height:100%;background:linear-gradient(90deg,#1f6feb,#38bdf8)}
 svg{width:100%;height:90px;display:block;margin-top:8px}
 .rojo{color:#ff7b72} .verde{color:#3fb950} .vacio{color:#8b98a9}
</style></head><body><main>
<h1>🧠 TABLERO DE JARVIS</h1>
<div class="fila" id="numeros"></div>
<section><h2>🖥️ Entrenamiento (GPU)</h2><div id="gpu" class="vacio">Cargando…</div></section>
<section><h2>🧠 Cerebro de Jarvis</h2><div id="cerebro" class="vacio">Cargando…</div></section>
<section><h2>📝 Examen diario</h2>
 <div class="meta">Formato: <b>P:</b> pregunta / <b>R:</b> respuesta, o <b>pregunta | respuesta</b>.
 Las fijas se guardan para todos los días. Estas preguntas NUNCA se usan para entrenarlo.</div>
 <div class="meta" style="margin-top:8px">Preguntas fijas (tu regla para medir, ~20):</div>
 <textarea id="fijas" rows="5" placeholder="P: ¿En qué estado está Cancún?&#10;R: Quintana Roo"></textarea>
 <div class="meta">Preguntas de hoy (las de Muse, ~30):</div>
 <textarea id="hoy" rows="6" placeholder="Pega aquí las preguntas de hoy"></textarea>
 <button class="ok" id="examinar">📝 Examinar a Jarvis</button> <span id="examen_estado" class="meta"></span>
 <div id="examen_res"></div></section>
<section><h2>📥 Por revisar</h2>
 <div class="meta">Lo que enseñó la gente. ✅ = Jarvis lo aprende · ✏️ = lo corriges y lo aprende · 🗑️ = se borra.</div>
 <div id="pendientes"></div></section>
<section><h2>📒 Libreta (lo que investigó)</h2><div id="libreta"></div></section>
</main><script>
const tipos={premio:'👍 Premio',correccion:'✏️ Corrección',ensenanza:'📚 Enseñanza'};
function el(tag,txt,cls){const e=document.createElement(tag);if(txt!=null)e.textContent=txt;if(cls)e.className=cls;return e;}
function fecha(s){return new Date(s*1000).toLocaleString('es-MX',{dateStyle:'short',timeStyle:'short'});}
async function post(url,datos){const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(datos)});return r.json();}
async function cargar(){
 const j=await (await fetch('/admin/datos')).json(), e=j.estado, g=j.gpu;
 const nums=document.getElementById('numeros');nums.innerHTML='';
 [[e.lecciones,'cosas aprendidas de la gente'],[e.pendientes,'por revisar'],[j.total_libreta,'temas en la libreta'],
  [g.pasos!=null?g.pasos.toLocaleString('es-MX'):'?','pasos de entrenamiento']].forEach(([n,t])=>{
   const d=el('div',null,'num');d.append(el('b',String(n)),el('span',t));nums.append(d);});
 const gpu=document.getElementById('gpu');gpu.innerHTML='';gpu.className='';
 const st=g.maquina==='RUNNING'?['🟢 Entrenando','verde']:g.maquina==='TERMINATED'?['🔴 Apagada','rojo']:['⚪ '+(g.maquina||'No se pudo ver'),'vacio'];
 gpu.append(el('div',st[0]+(g.zona?' · '+g.zona:''),st[1]));
 if(g.ultimo)gpu.append(el('div','Último: '+g.ultimo,'meta'));
 if(g.error){gpu.append(el('div','⚠️ Hay un error que detiene al vigilante:','rojo'),el('pre',g.error));}
 cerebro(g.ficha||{});
 const pen=document.getElementById('pendientes');pen.innerHTML='';
 if(!j.pendientes.length)pen.append(el('div','Nada por revisar 🎉','vacio'));
 j.pendientes.forEach(p=>{const d=el('div',null,'item');
  d.append(el('div',(tipos[p.tipo]||p.tipo)+' · '+fecha(p.fecha),'meta'));
  const t=el('textarea');t.value=p.texto;t.rows=Math.min(6,p.texto.split('\\n').length+1);d.append(t);
  const a=el('button','✅ Aprobar','ok'),b=el('button','🗑️ Borrar','no');
  a.onclick=async()=>{await post('/admin/revisar',{id:p.id,accion:'aprobar',texto:t.value});cargar();};
  b.onclick=async()=>{await post('/admin/revisar',{id:p.id,accion:'borrar'});cargar();};
  d.append(a,b);pen.append(d);});
 const lib=document.getElementById('libreta');lib.innerHTML='';
 if(!j.libreta.length)lib.append(el('div','Todavía no investiga nada','vacio'));
 j.libreta.forEach(x=>{const d=el('div',null,'item');
  d.append(el('div','“'+x.tema+'” · '+fecha(x.fecha),'meta'),el('div',x.respuesta));
  const s=el('div',x.fuente,'meta');d.append(s);
  const b=el('button','🗑️ Borrar tema','no');b.onclick=async()=>{if(confirm('¿Borrar “'+x.tema+'”? La próxima vez lo vuelve a investigar.')){await post('/admin/borrar_tema',{tema:x.tema});cargar();}};
  d.append(b);lib.append(d);});
}
function mx(n){return n==null?'?':n.toLocaleString('es-MX');}
function corto(n){if(n==null)return '?';if(n>=1e9)return (n/1e9).toFixed(2)+' mil millones';if(n>=1e6)return (n/1e6).toFixed(1)+' millones';return mx(n);}
function barra(cont,titulo,valor,total){if(valor==null||!total)return;const p=Math.min(100,100*valor/total);
 cont.append(el('div',titulo+': '+mx(valor)+' de '+mx(total)+' ('+p.toFixed(1)+'%)','meta'));
 const b=el('div',null,'barra'),r=el('div');r.style.width=p+'%';b.append(r);cont.append(b);}
function cerebro(f){const c=document.getElementById('cerebro');c.innerHTML='';c.className='';
 const filas=[['Parámetros',corto(f.parametros)],['Capas',mx(f.capas)],['Dimensión interna',mx(f.d)],
  ['Cabezas de atención',mx(f.cabezas)],['Contexto (tokens que ve a la vez)',mx(f.contexto)],
  ['Tokenizador',f.vocabulario?mx(f.vocabulario)+' piezas':'?'],['Texto que tiene',f.letras?(f.letras/1e9).toFixed(2)+' GB':'?'],
  ['Tokens',corto(f.tokens)],['Velocidad',f.tokens_seg?mx(f.tokens_seg)+' tokens/s · '+f.s_por_paso+' s/paso':'?'],
  ['Motor',(f.motor||'?')+(f.gpu?' · '+f.gpu:'')],
  ['Error de prueba',f.error_prueba!=null?f.error_prueba.toFixed(3):'?']];
 const d=el('div',null,'datos');filas.forEach(([a,b])=>d.append(el('span',a),el('span',b)));c.append(d);
 c.append(el('div','\u00a0'));
 barra(c,'Pasos (ciclo 2)',f.pasos,f.meta_ciclo);
 barra(c,'📚 Wikipedia en español (artículos)',f.articulos,f.articulos_total);
 if(f.ingles_mb!=null)barra(c,'🇺🇸 Inglés bajado (MB)',f.ingles_mb,f.ingles_meta_mb);
 const h=f.historia_prueba||[];
 if(h.length>1){c.append(el('div','📉 Error de prueba (si baja, está aprendiendo):','meta'));
  const ys=h.map(x=>x[1]),mn=Math.min(...ys),mxv=Math.max(...ys),W=300,H=80,
   pts=h.map((x,i)=>[(i/(h.length-1))*W,H-4-((x[1]-mn)/((mxv-mn)||1))*(H-8)]);
  const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 '+W+' '+H);svg.setAttribute('preserveAspectRatio','none');
  const pl=document.createElementNS(ns,'polyline');pl.setAttribute('points',pts.map(p=>p.join(',')).join(' '));
  pl.setAttribute('fill','none');pl.setAttribute('stroke','#38bdf8');pl.setAttribute('stroke-width','2');pl.setAttribute('vector-effect','non-scaling-stroke');
  svg.append(pl);c.append(svg);
  c.append(el('div','De '+ys[0].toFixed(3)+' a '+ys[ys.length-1].toFixed(3)+' en las últimas '+h.length+' rondas','meta'));}
 else c.append(el('div','La gráfica del error aparece cuando la GPU termine sus siguientes rondas.','meta'));}
function pct(a){return a&&a[1]?Math.round(100*a[0]/a[1]):0;}
function linea(svg,ns,h,clave,color,W,H){const pts=h.map((x,i)=>[(h.length>1?i/(h.length-1):0)*W,H-4-pct(x[clave])/100*(H-8)]);
 const pl=document.createElementNS(ns,'polyline');pl.setAttribute('points',pts.map(p=>p.join(',')).join(' '));pl.setAttribute('fill','none');
 pl.setAttribute('stroke',color);pl.setAttribute('stroke-width','2');pl.setAttribute('vector-effect','non-scaling-stroke');svg.append(pl);}
let examenTimer=null,fijasCargadas=false;
async function cargarExamen(){const j=await (await fetch('/admin/examen')).json();
 if(!fijasCargadas){document.getElementById('fijas').value=j.fijas||'';fijasCargadas=true;}
 const est=document.getElementById('examen_estado');
 if(j.estado.corriendo){est.textContent='Jarvis está contestando… '+j.estado.avance+' de '+j.estado.total;
  if(!examenTimer)examenTimer=setInterval(cargarExamen,4000);return;}
 if(examenTimer){clearInterval(examenTimer);examenTimer=null;}est.textContent='';
 const r=document.getElementById('examen_res');r.innerHTML='';const h=j.historia||[];if(!h.length)return;
 const u=h[h.length-1];const d=el('div',null,'datos');
 [['Calificación de hoy',pct(u.total)+'% ('+u.total[0]+' de '+u.total[1]+')'],['Fijas (la regla)',u.fijas[1]?pct(u.fijas)+'% ('+u.fijas[0]+'/'+u.fijas[1]+')':'—'],
  ['Nuevas de hoy',u.hoy[1]?pct(u.hoy)+'% ('+u.hoy[0]+'/'+u.hoy[1]+')':'—'],['Fecha',fecha(u.fecha)]].forEach(([a,b])=>d.append(el('span',a),el('span',b)));r.append(d);
 if(h.length>1){r.append(el('div','📈 Calificación día por día (azul: total · verde: fijas):','meta'));
  const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 300 80');svg.setAttribute('preserveAspectRatio','none');
  linea(svg,ns,h,'total','#38bdf8',300,80);linea(svg,ns,h,'fijas','#3fb950',300,80);r.append(svg);}
 (j.ultimo||[]).forEach(x=>{const it=el('div',null,'item');it.append(el('div',(x.bien?'✅ ':'❌ ')+(x.tipo==='fija'?'[fija] ':'')+x.pregunta,'meta'),
  el('div','Jarvis: '+x.jarvis),el('div','Correcta: '+x.correcta,'meta'));r.append(it);});}
document.getElementById('examinar').onclick=async()=>{const est=document.getElementById('examen_estado');
 const j=await post('/admin/examen',{fijas:document.getElementById('fijas').value,hoy:document.getElementById('hoy').value});
 if(!j.ok){est.textContent='⚠️ '+(j.error||'no se pudo');return;}est.textContent='Empezando ('+j.total+' preguntas)…';cargarExamen();};
cargarExamen();
cargar();setInterval(cargar,60000);
</script></body></html>"""
