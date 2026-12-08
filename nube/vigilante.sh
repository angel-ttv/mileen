#!/bin/bash
# Vigilante de Jarvis: corre en la máquina de la página (jarvis-charla), que
# siempre está prendida, cada 10 minutos. Si Google apagó la máquina de la
# GPU (por ser Spot), la vuelve a prender; si en esa zona ya no hay GPU, la
# borra y la crea donde haya (con arrancar_vm.sh). El cerebro vive en la
# cubeta, así que no se pierde nada.
#
# NO la prende si:
#   - existe gs://CUBETA/PAUSA          (tú la apagaste a propósito)
#   - existe gs://CUBETA/ultimo_error.log (se apagó por un error: primero
#     hay que arreglarlo; luego borra ese archivo y el vigilante sigue)
#
# Pausar:     echo 1 | gcloud storage cp - gs://CUBETA/PAUSA
# Reanudar:   gcloud storage rm gs://CUBETA/PAUSA
# Ver qué hizo:  gcloud storage cat gs://CUBETA/vigilante.log | tail -n 20

META=http://metadata.google.internal/computeMetadata/v1/instance/attributes
CUBETA=$(curl -s -H "Metadata-Flavor: Google" $META/cubeta)
LOG=/opt/charla/vigilante.log
DIR=$(cd "$(dirname "$0")" && pwd)
anota() { echo "$(date -u '+%F %T') $*" >> "$LOG"; }
sube_log() {
  tail -n 300 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"
  gcloud storage cp "$LOG" "gs://$CUBETA/vigilante.log" > /dev/null 2>&1
}

# La página (esta máquina) carga el Jarvis que platica más nuevo cuando la
# GPU termina uno (cada mañana): así el examen mide lo que aprendió anoche.
# Se borra jarvis_bebe (lo que la página aprendía sola): lo aprobado ya va en
# mis_textos y el Jarvis grande lo aprende en la ronda de pláticas.
# Huella del archivo: los grandes (subidos en pedazos) no tienen md5, así
# que usamos crc32c y, si tampoco hay, la fecha en que se subió.
NUEVO=$(gcloud storage objects describe "gs://$CUBETA/jarvis/jarvis_platica.npz" \
  --format="value(crc32c_hash,update_time)" 2>/dev/null | tr -s '[:space:]' ' ' | sed 's/ *$//')
# Candado: un Jarvis que pese más del 40% de la memoria tumbaría la página
# (con 4 GB: máx ~1.6 GB; con 16 GB: ~6.4 GB, ahí sí cabe el de 1 B).
TAM=$(gcloud storage objects describe "gs://$CUBETA/jarvis/jarvis_platica.npz" \
  --format="value(size)" 2>/dev/null)
MAX_PAGINA=${MAX_PAGINA:-$(awk '/MemTotal/ {printf "%d", $2 * 1024 * 0.4}' /proc/meminfo)}
if [ -n "$NUEVO" ] && [ "${TAM:-0}" -gt "$MAX_PAGINA" ] \
   && [ "$NUEVO" != "$(cat /opt/charla/platica_grande.txt 2>/dev/null)" ]; then
  anota "🐘 El Jarvis que platica nuevo pesa $((TAM / 1000000)) MB: no cabe en la página. Me quedo con el de antes."
  echo "$NUEVO" > /opt/charla/platica_grande.txt
  NUEVO=""
elif [ "${TAM:-0}" -gt "$MAX_PAGINA" ]; then
  NUEVO=""
fi
if [ -n "$NUEVO" ] && [ "$NUEVO" != "$(cat /opt/charla/platica_cargado.txt 2>/dev/null)" ]; then
  if gcloud storage cp "gs://$CUBETA/jarvis/jarvis_platica.npz" \
       /opt/charla/cerebro/jarvis_platica.tmp.npz >> "$LOG" 2>&1; then
    systemctl stop jarvis-charla
    mv /opt/charla/cerebro/jarvis_platica.tmp.npz /opt/charla/cerebro/jarvis_platica.npz
    rm -f /opt/charla/cerebro/jarvis_bebe.npz
    gcloud storage rm "gs://$CUBETA/charla/jarvis_bebe.npz" > /dev/null 2>&1
    systemctl start jarvis-charla
    echo "$NUEVO" > /opt/charla/platica_cargado.txt
    anota "🗣️ La página ya usa el Jarvis que platica más nuevo."
    sube_log
  else
    rm -f /opt/charla/cerebro/jarvis_platica.tmp.npz
    anota "⚠️ No pude bajar el Jarvis que platica nuevo (¿disco lleno?): $(df -h /opt/charla | tail -1 | awk '{print "libre " $4}')"
    sube_log
  fi
fi

if gcloud storage ls "gs://$CUBETA/PAUSA" > /dev/null 2>&1; then
  exit 0                                   # pausado: no hace nada ni anota
fi

# HASTA (opcional): fecha límite para entrenar, en hora de Cancún.
# El archivo gs://CUBETA/HASTA tiene la fecha, ej. "2026-12-15": ese día
# todavía entrena; desde el siguiente apaga la GPU y pone PAUSA (para que no
# siga cobrando si nadie la revisa).
#   Poner:  echo 2026-12-15 | gcloud storage cp - gs://CUBETA/HASTA
HASTA=$(gcloud storage cat "gs://$CUBETA/HASTA" 2>/dev/null | tr -dc '0-9-')
if [ -n "$HASTA" ] && [ "$(TZ=America/Cancun date +%F)" \> "$HASTA" ]; then
  INFO=$(gcloud compute instances list --filter="name~^jarvis$" \
    --format="value(zone.basename(),status)" 2>>"$LOG")
  ZONA=$(echo "$INFO" | awk '{print $1}')
  if [ "$(echo "$INFO" | awk '{print $2}')" = "RUNNING" ]; then
    anota "📅 Ya pasó la fecha límite ($HASTA). Apago a Jarvis y lo dejo en pausa."
    gcloud compute instances stop jarvis --zone="$ZONA" --discard-local-ssd=false >> "$LOG" 2>&1 \
      || gcloud compute instances stop jarvis --zone="$ZONA" --discard-local-ssd=true >> "$LOG" 2>&1
  fi
  echo "fecha límite $HASTA" | gcloud storage cp - "gs://$CUBETA/PAUSA" > /dev/null 2>&1
  gcloud storage mv "gs://$CUBETA/HASTA" "gs://$CUBETA/HASTA_cumplido" > /dev/null 2>&1
  sube_log
  exit 0
fi

# HORARIO (opcional): entrenar solo unas horas al día, en hora de Cancún.
# El archivo gs://CUBETA/HORARIO tiene "hora_de_inicio horas", ej. "23 8"
# = de 11 pm a 7 am. Fuera de ese horario el vigilante APAGA la GPU.
#   Poner:   echo "23 8" | gcloud storage cp - gs://CUBETA/HORARIO
#   Quitar (24/7 otra vez):  gcloud storage rm gs://CUBETA/HORARIO
HORARIO=$(gcloud storage cat "gs://$CUBETA/HORARIO" 2>/dev/null)
if [ -n "$HORARIO" ]; then
  INICIO=$(echo "$HORARIO" | awk '{print $1+0}')
  HORAS=$(echo "$HORARIO" | awk '{print $2+0}')
  AHORA=$(TZ=America/Cancun date +%-H)
  DESDE_INICIO=$(( (AHORA - INICIO + 24) % 24 ))
  if [ "$DESDE_INICIO" -ge "$HORAS" ]; then
    INFO=$(gcloud compute instances list --filter="name~^jarvis$" \
      --format="value(zone.basename(),status)" 2>>"$LOG")
    ZONA=$(echo "$INFO" | awk '{print $1}')
    if [ "$(echo "$INFO" | awk '{print $2}')" = "RUNNING" ]; then
      anota "⏰ Fuera de horario ($INICIO:00, $HORAS h). Apago a Jarvis."
      # El cerebro se sube solo cada 10 minutos: se pierden máx. ~10 min.
      # La H100 trae disco local: hay que decir si se conserva o no.
      gcloud compute instances stop jarvis --zone="$ZONA" --discard-local-ssd=false >> "$LOG" 2>&1 \
        || gcloud compute instances stop jarvis --zone="$ZONA" >> "$LOG" 2>&1
      sube_log
    fi
    exit 0
  fi
  # Última hora de la noche: pedirle a la GPU una ronda de pláticas con el
  # cerebro de esta noche (una vez por noche). En la mañana la página lo carga.
  if [ "$DESDE_INICIO" -eq $(( HORAS - 1 )) ]; then
    NOCHE=$(TZ=America/Cancun date -d "-${DESDE_INICIO} hours" +%F)
    if [ "$(gcloud storage cat "gs://$CUBETA/PLATICA_NOCHE" 2>/dev/null)" != "$NOCHE" ]; then
      echo 1 | gcloud storage cp - "gs://$CUBETA/jarvis/ENSENAR_A_PLATICAR" > /dev/null 2>&1
      echo "$NOCHE" | gcloud storage cp - "gs://$CUBETA/PLATICA_NOCHE" > /dev/null 2>&1
      anota "🗣️ Última hora de la noche: pido la ronda de pláticas."
      sube_log
    fi
  fi
fi
if gcloud storage ls "gs://$CUBETA/ultimo_error.log" > /dev/null 2>&1; then
  anota "🛑 Hay un ultimo_error.log: no prendo a Jarvis hasta que se arregle."
  sube_log; exit 0
fi

# GPUS (opcional): intercalar GPUs, una por día. El archivo gs://CUBETA/GPUS
# tiene los tipos de máquina separados por espacio, ej.
#   echo "a2-highgpu-1g a3-highgpu-1g" | gcloud storage cp - gs://CUBETA/GPUS
#   (a2-highgpu-1g = A100 · a3-highgpu-1g = H100 · g2-standard-8 = L4)
# Quitar (volver a la L4 de siempre):  gcloud storage rm gs://CUBETA/GPUS
GPUS=$(gcloud storage cat "gs://$CUBETA/GPUS" 2>/dev/null)
if [ -n "$GPUS" ]; then
  set -- $GPUS
  # El "día" es el del inicio del horario (de 11 pm a 7 am cuenta como uno).
  DIA=$(TZ=America/Cancun date -d "-${DESDE_INICIO:-0} hours" +%j)
  N=$(( (10#$DIA) % $# + 1 ))
  DESEADO=${!N}
  # Con precios (gs://CUBETA/PRECIOS, pesos por hora) y las GPUs ya medidas
  # con este tamaño de Jarvis, se queda con la que da más tokens por peso.
  # Mientras falte medir alguna, sigue turnando. Ver nube/elegir_gpu.py.
  PRECIOS=$(gcloud storage cat "gs://$CUBETA/PRECIOS" 2>/dev/null)
  if [ -n "$PRECIOS" ] && gcloud storage cp "gs://$CUBETA/jarvis/ficha.json" \
       /tmp/ficha_gpu.json > /dev/null 2>&1; then
    MEJOR=$(python3 "$DIR/elegir_gpu.py" /tmp/ficha_gpu.json "$GPUS" "$PRECIOS" 2>>"$LOG")
    [ -n "$MEJOR" ] && DESEADO=$MEJOR
  fi
  CANDIDATOS=""
  for Z in us-central1-a us-central1-b us-central1-c us-central1-f; do
    CANDIDATOS="$CANDIDATOS $Z:$DESEADO:"
  done
  export CANDIDATOS
  INFO=$(gcloud compute instances list --filter="name~^jarvis$" \
    --format="value(zone.basename(),machineType.basename())" 2>>"$LOG")
  ZONA=$(echo "$INFO" | awk '{print $1}')
  TIPO_ACTUAL=$(echo "$INFO" | awk '{print $2}')
  if [ -n "$TIPO_ACTUAL" ] && [ "$TIPO_ACTUAL" != "$DESEADO" ]; then
    anota "🔄 Hoy toca $DESEADO (había $TIPO_ACTUAL). Cambio la máquina."
    gcloud compute instances delete jarvis --zone="$ZONA" --quiet >> "$LOG" 2>&1
  fi
fi

INFO=$(gcloud compute instances list --filter="name~^jarvis$" \
  --format="value(zone.basename(),status)" 2>>"$LOG")
ZONA=$(echo "$INFO" | awk '{print $1}')
ESTADO=$(echo "$INFO" | awk '{print $2}')

case "$ESTADO" in
  RUNNING|PROVISIONING|STAGING|STOPPING|SUSPENDING|REPAIRING)
    exit 0 ;;                              # anda bien (o está cambiando)
  TERMINATED|STOPPED|SUSPENDED)
    anota "Jarvis está apagado en $ZONA. Lo prendo…"
    if gcloud compute instances start jarvis --zone="$ZONA" >> "$LOG" 2>&1; then
      anota "✅ Prendido otra vez en $ZONA."
      sube_log; exit 0
    fi
    anota "No hay GPU en $ZONA. Lo borro y lo creo en otra zona."
    gcloud compute instances delete jarvis --zone="$ZONA" --quiet >> "$LOG" 2>&1
    ;;
  "")
    anota "No existe la máquina jarvis. La creo." ;;
  *)
    anota "Estado raro: $ESTADO. No toco nada."
    sube_log; exit 0 ;;
esac

if (cd "$DIR" && bash arrancar_vm.sh) >> "$LOG" 2>&1; then
  anota "✅ Jarvis creado otra vez: $(gcloud compute instances list \
    --filter='name~^jarvis$' --format='value(zone.basename())')"
else
  anota "😕 No hubo GPU libre en ninguna zona. Pruebo en 10 minutos."
fi
sube_log
