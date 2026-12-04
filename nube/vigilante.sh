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

if gcloud storage ls "gs://$CUBETA/PAUSA" > /dev/null 2>&1; then
  exit 0                                   # pausado: no hace nada ni anota
fi
if gcloud storage ls "gs://$CUBETA/ultimo_error.log" > /dev/null 2>&1; then
  anota "🛑 Hay un ultimo_error.log: no prendo a Jarvis hasta que se arregle."
  sube_log; exit 0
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
