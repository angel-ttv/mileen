#!/bin/bash
# Esto corre SOLO dentro de la máquina de Google Cloud cada vez que prende.
# No lo corras tú: arrancar_vm.sh se lo pasa a la máquina.
#
# Qué hace:
#   1. Espera a que la GPU esté lista.
#   2. Baja (o actualiza) Mileen desde tu GitHub.
#   3. Baja el cerebro de Jarvis de la cubeta.
#   4. Entrena sin parar. Cada 10 minutos sube el cerebro a la cubeta.

CUBETA=$(curl -s -H "Metadata-Flavor: Google" \
  http://metadata.google.internal/computeMetadata/v1/instance/attributes/cubeta)
CASA=/opt/jarvis
CEREBRO=$CASA/cerebro
LOG=$CASA/entrenamiento.log
mkdir -p "$CEREBRO"
cd "$CASA"

echo "=== Jarvis despertó: $(date) ===" >> "$LOG"

# 0) Usar siempre la versión más nueva de este script (la de GitHub). Así,
#    cuando se mejora Mileen, basta con reiniciar la máquina.
if [ -d mileen ]; then
  git -C mileen pull >> "$LOG" 2>&1
else
  git clone https://github.com/angel-ttv/mileen.git >> "$LOG" 2>&1
fi
if [ -z "$JARVIS_ACTUALIZADO" ] && [ -f mileen/nube/inicio.sh ] \
   && ! cmp -s "$0" mileen/nube/inicio.sh; then
  echo "(uso el inicio.sh nuevo de GitHub)" >> "$LOG"
  export JARVIS_ACTUALIZADO=1
  exec bash mileen/nube/inicio.sh
fi

# 1) Esperar la GPU (la primera vez instala el driver y tarda unos minutos).
for i in $(seq 1 90); do
  nvidia-smi > /dev/null 2>&1 && break
  sleep 10
done
nvidia-smi >> "$LOG" 2>&1

# 2) Mileen (ya se bajó arriba) y lo que necesita.
command -v g++ > /dev/null || apt-get install -y -q g++ >> "$LOG" 2>&1
# Python propio de Jarvis (un "venv"): Ubuntu nuevo no trae "python" ni deja
# instalar paquetes en el del sistema. Se crea una vez y se reusa.
if [ ! -x "$CASA/venv/bin/python" ]; then
  apt-get update -q >> "$LOG" 2>&1
  apt-get install -y -q python3-venv python3-pip >> "$LOG" 2>&1
  python3 -m venv "$CASA/venv" >> "$LOG" 2>&1
fi
PY="$CASA/venv/bin/python"
"$PY" -m pip install -q --upgrade pip >> "$LOG" 2>&1
"$PY" -m pip install -q numpy cupy-cuda12x datasets >> "$LOG" 2>&1
"$PY" -c "import cupy; print('CuPy ve', cupy.cuda.runtime.getDeviceCount(), 'GPU')" >> "$LOG" 2>&1
# PyTorch: desde dic 2026 Jarvis entrena con PyTorch (jarvis_pt/), mucho más
# rápido. Mileen se sigue usando para enseñarle a platicar y en la página.
# Para volver a Mileen: ponle a la máquina el metadata  motor=mileen
#   gcloud compute instances add-metadata jarvis --zone=ZONA --metadata=motor=mileen
MOTOR=$(curl -sf -H "Metadata-Flavor: Google" \
  http://metadata.google.internal/computeMetadata/v1/instance/attributes/motor)
MOTOR=${MOTOR:-pytorch}
if [ "$MOTOR" = "pytorch" ]; then
  "$PY" -m pip install -q torch >> "$LOG" 2>&1
  "$PY" -c "import torch; print('PyTorch', torch.__version__, 've GPU:', torch.cuda.is_available())" >> "$LOG" 2>&1
fi

# 3) Cerebro desde la cubeta.
# leidos/ no se baja: ya se leyó y con 200 GB no cabría en el disco.
gcloud storage rsync -r -x '^leidos/.*' "gs://$CUBETA/jarvis" "$CEREBRO" >> "$LOG" 2>&1
if [ ! -f "$CEREBRO/jarvis_v0.npz" ]; then
  # Sin cerebro empezaría de cero: mejor no gastar y apagar.
  echo "=== 🛑 No encontré gs://$CUBETA/jarvis/jarvis_v0.npz. Súbelo primero. Apago. ===" >> "$LOG"
  gcloud storage cp "$LOG" "gs://$CUBETA/ultimo_error.log" > /dev/null 2>&1
  shutdown -h now
  exit 1
fi

# 4) Subir el cerebro cada 10 minutos (por si Google apaga la máquina Spot).
(
  while true; do
    sleep 600
    # Si Jarvis está guardando, espera a que termine (máx. 5 min) para no
    # subir archivos de rondas distintas.
    for _ in $(seq 60); do [ -f "$CEREBRO/GUARDANDO" ] || break; sleep 5; done
    gcloud storage rsync -r -x 'GUARDANDO|.*\.tmp.*' "$CEREBRO" "gs://$CUBETA/jarvis" > /dev/null 2>&1
    # El registro también, para verlo sin entrar a la máquina:
    #   gcloud storage cat gs://CUBETA/entrenamiento.log | tail -n 30
    gcloud storage cp "$LOG" "gs://$CUBETA/entrenamiento.log" > /dev/null 2>&1
  done
) &

export JARVIS_CARPETA=$CEREBRO

# ¿Pediste agrandar el tokenizador? (gs://CUBETA/jarvis/CAMBIAR_TOKENIZADOR)
if [ -f "$CEREBRO/CAMBIAR_TOKENIZADOR" ]; then
  echo "=== 🔤 Agrandando el tokenizador: $(date) ===" >> "$LOG"
  # El aviso puede traer el tamaño: echo 32000 | gcloud storage cp - .../CAMBIAR_TOKENIZADOR
  TAM_VOCAB=$(tr -dc '0-9' < "$CEREBRO/CAMBIAR_TOKENIZADOR")
  ( cd "$CASA/mileen" && "$PY" cambiar_tokenizador.py --tamano "${TAM_VOCAB:-${JARVIS_TAMANO_VOCAB:-16000}}" ) >> "$LOG" 2>&1
  rm -f "$CEREBRO/CAMBIAR_TOKENIZADOR"
  gcloud storage rm "gs://$CUBETA/jarvis/CAMBIAR_TOKENIZADOR" >> "$LOG" 2>&1
  gcloud storage rsync -r "$CEREBRO" "gs://$CUBETA/jarvis" >> "$LOG" 2>&1
fi
export JARVIS_PASOS=3000
# Lote según la memoria de la GPU: L4 (24 GB) aguanta 8; T4 (16 GB) solo 4.
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "${MEM:-0}" -ge 20000 ]; then
  export JARVIS_LOTE=8 JARVIS_ACUMULAR=4
else
  export JARVIS_LOTE=4 JARVIS_ACUMULAR=8
fi
echo "GPU con ${MEM} MiB → lote $JARVIS_LOTE × $JARVIS_ACUMULAR" >> "$LOG"
export MILEEN_MEDIA=1         # fp16: más rápido
export PYTHONUNBUFFERED=1     # que el log se escriba al momento
cd "$CASA/mileen"

# ¿Pediste enseñarle a platicar? (gs://CUBETA/jarvis/ENSENAR_A_PLATICAR)
# Baja miles de pláticas de ejemplo, junta las correcciones de la página
# y crea un jarvis_platica.npz nuevo. Luego sigue entrenando normal.
ensenar_a_platicar() {
  gcloud storage ls "gs://$CUBETA/jarvis/ENSENAR_A_PLATICAR" > /dev/null 2>&1 || return 0
  echo "=== 🗣️ Enseñando a platicar: $(date) ===" >> "$LOG"
  git -C "$CASA/mileen" pull -q >> "$LOG" 2>&1   # usar las pláticas más nuevas
  mkdir -p "$CEREBRO/platicas"
  gcloud storage cp "gs://$CUBETA/charla/mis_textos/voz.txt" \
    "$CEREBRO/platicas/pagina.txt" >> "$LOG" 2>&1 || true
  "$PY" bajar_platicas.py >> "$LOG" 2>&1
  AJUSTADOR=ajustar_jarvis.py
  [ "$MOTOR" = "pytorch" ] && AJUSTADOR=jarvis_pt/ajustar.py
  if JARVIS_PASOS_PLATICA=${JARVIS_PASOS_PLATICA:-3000} "$PY" "$AJUSTADOR" >> "$LOG" 2>&1 \
     || { [ "$AJUSTADOR" != ajustar_jarvis.py ] \
          && echo "=== ⚠️ PyTorch no pudo enseñarle a platicar; pruebo con Mileen ===" >> "$LOG" \
          && JARVIS_PASOS_PLATICA=${JARVIS_PASOS_PLATICA:-3000} "$PY" ajustar_jarvis.py >> "$LOG" 2>&1; }; then
    rm -f "$CEREBRO/ENSENAR_A_PLATICAR"
    gcloud storage rm "gs://$CUBETA/jarvis/ENSENAR_A_PLATICAR" >> "$LOG" 2>&1
    gcloud storage rsync -r "$CEREBRO" "gs://$CUBETA/jarvis" >> "$LOG" 2>&1
    echo "=== ✅ jarvis_platica listo: $(date) ===" >> "$LOG"
  else
    echo "=== ⚠️ No pude enseñarle a platicar; sigo entrenando normal. ===" >> "$LOG"
    rm -f "$CEREBRO/ENSENAR_A_PLATICAR"
    gcloud storage mv "gs://$CUBETA/jarvis/ENSENAR_A_PLATICAR" \
      "gs://$CUBETA/ENSENAR_A_PLATICAR_fallo" >> "$LOG" 2>&1
  fi
}

# ¿Pediste comparar con SmolLM2? (gs://CUBETA/jarvis/COMPARAR)
# El aviso trae qué cerebro comparar, ej.: echo respaldo_335M.npz | ... COMPARAR
# Corre en una carpeta aparte (no toca el entrenamiento) y sube el resultado
# a gs://CUBETA/jarvis/comparacion_smollm.json y comparacion_smollm.log.
comparar_si_lo_piden() {
  local CUAL
  CUAL=$(gcloud storage cat "gs://$CUBETA/jarvis/COMPARAR" 2>/dev/null | tr -d '[:space:]')
  [ -n "$CUAL" ] || return 0
  gcloud storage rm "gs://$CUBETA/jarvis/COMPARAR" >> "$LOG" 2>&1
  echo "=== 📏 Comparando $CUAL con SmolLM2: $(date) ===" >> "$LOG"
  local DIR=$CASA/comparar
  rm -rf "$DIR"; mkdir -p "$DIR"
  if gcloud storage cp "gs://$CUBETA/jarvis/$CUAL" "$DIR/jarvis_v0.npz" >> "$LOG" 2>&1 \
     && cp "$CEREBRO/tokenizador.json" "$DIR/"; then
    "$PY" -m pip install -q datasets transformers >> "$LOG" 2>&1
    JARVIS_CARPETA="$DIR" "$PY" comparar_smollm.py --docs 300 > "$DIR/comparacion_smollm.log" 2>&1
    tail -5 "$DIR/comparacion_smollm.log" >> "$LOG"
    gcloud storage cp "$DIR/comparacion_smollm.log" "gs://$CUBETA/jarvis/" >> "$LOG" 2>&1
    [ -f "$DIR/comparacion_smollm.json" ] && \
      gcloud storage cp "$DIR/comparacion_smollm.json" "gs://$CUBETA/jarvis/" >> "$LOG" 2>&1
  else
    echo "=== ⚠️ No encontré gs://$CUBETA/jarvis/$CUAL para comparar ===" >> "$LOG"
  fi
  rm -rf "$DIR"
}

while true; do
  # Código nuevo de GitHub en cada vuelta (sin reiniciar la máquina).
  git -C "$CASA/mileen" pull -q >> "$LOG" 2>&1 || true
  ensenar_a_platicar
  comparar_si_lo_piden
  # Lo que Jarvis investigó en la página (Wikipedia/DuckDuckGo): lo lee aquí.
  mkdir -p "$CEREBRO/mis_textos"
  gcloud storage cp "gs://$CUBETA/charla/mis_textos/investigado.txt" \
    "$CEREBRO/mis_textos/investigado.txt" > /dev/null 2>&1 || true
  # Lector automático: si ya releyó mucho su texto, baja texto nuevo.
  # Mezcla: más Wikipedia (datos y cultura general) y menos web, con el mismo
  # total (~2.3 GB) para no llenar la memoria al convertir a tokens.
  # Inglés: se prende con gs://CUBETA/jarvis/INGLES (los MB por vuelta).
  MB_EN=$(gcloud storage cat "gs://$CUBETA/jarvis/INGLES" 2>/dev/null | tr -dc '0-9')
  # ¿Pediste texto nuevo YA? (gs://CUBETA/jarvis/LEER_YA): baja sin esperar
  # a que termine de releer lo que tiene.
  LECT=${JARVIS_LECTURAS:-1}
  if gcloud storage rm "gs://$CUBETA/jarvis/LEER_YA" > /dev/null 2>&1; then
    echo "=== 📚 Me pediste texto nuevo ya: $(date) ===" >> "$LOG"
    LECT=0
  fi
  JARVIS_LECTURAS=$LECT JARVIS_MB_WIKI=${JARVIS_MB_WIKI:-1000} JARVIS_MB_NUEVOS=${JARVIS_MB_NUEVOS:-1300} \
    JARVIS_MB_INGLES=${MB_EN:-0} "$PY" lector_automatico.py >> "$LOG" 2>&1 || true
  if [ "$MOTOR" = "pytorch" ]; then
    ENTRENADOR=jarvis_pt/entrenar.py
  else
    ENTRENADOR=entrenar_jarvis.py
  fi
  if "$PY" "$ENTRENADOR" >> "$LOG" 2>&1; then
    :   # vuelta bien hecha
  elif [ "$MOTOR" = "pytorch" ]; then
    # PyTorch falló: en vez de apagar, sigue con Mileen (que ya funcionaba).
    echo "=== ⚠️ PyTorch falló: $(date). Sigo con Mileen. ===" >> "$LOG"
    gcloud storage cp "$LOG" "gs://$CUBETA/error_pytorch.log" > /dev/null 2>&1
    MOTOR=mileen
    continue
  else
    # Algo tronó: sube lo último bueno y APAGA la máquina para que no
    # siga cobrando sin hacer nada.
    echo "=== 🛑 Se detuvo por un error: $(date). Apago la máquina. ===" >> "$LOG"
    gcloud storage rsync -r "$CEREBRO" "gs://$CUBETA/jarvis" >> "$LOG" 2>&1
    gcloud storage cp "$LOG" "gs://$CUBETA/ultimo_error.log" > /dev/null 2>&1
    shutdown -h now
    exit 1
  fi
  gcloud storage rsync -r "$CEREBRO" "gs://$CUBETA/jarvis" >> "$LOG" 2>&1
  echo "=== Vuelta terminada: $(date). Sigo aprendiendo. ===" >> "$LOG"
  sleep 5
done
