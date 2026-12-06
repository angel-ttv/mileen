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
import secrets
import subprocess
import threading
import time
import uuid

from flask import Blueprint, jsonify, make_response, request

tablero = Blueprint("tablero", __name__)
_candado = threading.Lock()
_ctx = {}           # lo llena conectar(): carpeta, libreta, estado, aprobar
COOKIE = "jarvis_admin"
CUBETA = os.environ.get("JARVIS_CUBETA", "gs://jarvis-cerebro-jarvis-516620")


def conectar(app, carpeta, libreta, estado, aprobar):
    """Une el tablero a la página. aprobar(texto) = que Jarvis lo aprenda."""
    _ctx.update(carpeta=carpeta, libreta=libreta, estado=estado,
                aprobar=aprobar,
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
    _gpu["datos"] = {
        "maquina": status or maquina,
        "zona": zona, "pasos": pasos,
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
 .rojo{color:#ff7b72} .verde{color:#3fb950} .vacio{color:#8b98a9}
</style></head><body><main>
<h1>🧠 TABLERO DE JARVIS</h1>
<div class="fila" id="numeros"></div>
<section><h2>🖥️ Entrenamiento (GPU)</h2><div id="gpu" class="vacio">Cargando…</div></section>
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
cargar();setInterval(cargar,60000);
</script></body></html>"""
