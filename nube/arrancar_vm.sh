#!/bin/bash
# Crea la casa de Jarvis en Google Cloud: una máquina con GPU que entrena
# 24/7 y guarda su cerebro en una cubeta (Cloud Storage), no en tu Drive.
#
# Córrelo en Cloud Shell (el botón >_ arriba a la derecha en
# console.cloud.google.com):
#     git clone https://github.com/angel-ttv/mileen.git; cd mileen/nube
#     bash arrancar_vm.sh   (busca L4 en varias regiones; si no hay, T4)
#
# La máquina es "Spot": cuesta mucho menos, pero Google la puede apagar
# cuando necesita la GPU. No pasa nada: Jarvis se guarda cada ronda y cuando
# la vuelves a prender sigue desde donde se quedó.
set -e
cd "$(dirname "$0")"

PROYECTO=$(gcloud config get-value project 2>/dev/null)
CUBETA=${CUBETA:-jarvis-cerebro-$PROYECTO}

# Dónde buscar GPU. Primero L4 (rápida) en varias regiones; si no hay ninguna
# libre, T4 (más lenta, pero casi siempre hay). Formato: zona:tipo:gpu
CANDIDATOS=${CANDIDATOS:-"
us-central1-a:g2-standard-8:
us-central1-b:g2-standard-8:
us-central1-c:g2-standard-8:
us-east4-a:g2-standard-8:
us-east4-c:g2-standard-8:
us-east1-b:g2-standard-8:
us-east1-c:g2-standard-8:
us-east1-d:g2-standard-8:
us-west1-a:g2-standard-8:
us-west1-b:g2-standard-8:
us-west1-c:g2-standard-8:
us-west4-a:g2-standard-8:
us-west4-c:g2-standard-8:
us-central1-a:n1-standard-8:nvidia-tesla-t4
us-central1-b:n1-standard-8:nvidia-tesla-t4
us-central1-c:n1-standard-8:nvidia-tesla-t4
us-central1-f:n1-standard-8:nvidia-tesla-t4
us-east1-c:n1-standard-8:nvidia-tesla-t4
us-east1-d:n1-standard-8:nvidia-tesla-t4
us-east4-a:n1-standard-8:nvidia-tesla-t4
us-west1-a:n1-standard-8:nvidia-tesla-t4
us-west1-b:n1-standard-8:nvidia-tesla-t4
"}

# Imagen de Google que ya trae CUDA (lo que necesita CuPy para usar la GPU).
IMAGEN=$(gcloud compute images list --project=deeplearning-platform-release \
  --no-standard-images --filter="family~^common-cu12" \
  --sort-by=~creationTimestamp --limit=1 --format="value(family)")
echo "Proyecto: $PROYECTO | Imagen: $IMAGEN | Cubeta: $CUBETA"

# 1) La cubeta donde vive el cerebro de Jarvis (si ya existe, la deja igual).
gcloud storage buckets create "gs://$CUBETA" --location=us-central1 2>/dev/null \
  || echo "La cubeta ya existía, sigo."

# 2) La máquina: prueba cada lugar hasta que uno tenga GPU libre.
ZONA=""
for C in $CANDIDATOS; do
  Z=${C%%:*}; RESTO=${C#*:}; TIPO=${RESTO%%:*}; ACEL=${RESTO#*:}
  EXTRA=""
  FIN=STOP
  [ -n "$ACEL" ] && EXTRA="--accelerator=type=$ACEL,count=1"
  # H100 (a3): pide red gVNIC y disco balanced; trae SSD local, así que si
  # Google la quita se BORRA (el vigilante la vuelve a crear).
  case "$TIPO" in
    a3-*) EXTRA="--network-interface=nic-type=GVNIC --boot-disk-type=pd-balanced"
          FIN=DELETE ;;
  esac
  echo "Probando $Z con ${ACEL:-$TIPO}..."
  if gcloud compute instances create jarvis \
    --zone="$Z" \
    --machine-type="$TIPO" $EXTRA \
    --provisioning-model=SPOT \
    --instance-termination-action=$FIN \
    --maintenance-policy=TERMINATE \
    --image-project=deeplearning-platform-release \
    --image-family="$IMAGEN" \
    --boot-disk-size=200GB \
    --scopes=storage-rw \
    --metadata=install-nvidia-driver=True,cubeta="$CUBETA" \
    --metadata-from-file=startup-script=inicio.sh 2>/tmp/error_vm.txt; then
    ZONA=$Z
    break
  fi
  if grep -qi "already exists" /tmp/error_vm.txt; then
    echo "Ya tienes una máquina 'jarvis'. Para prenderla usa:"
    echo "  gcloud compute instances list   (para ver su zona)"
    echo "  gcloud compute instances start jarvis --zone=SU_ZONA"
    exit 1
  fi
  echo "   No se pudo ($(grep -o 'stockout\|does not exist\|Quota[^.]*\|QUOTA[A-Z_]*\|not enough resources' /tmp/error_vm.txt | head -1))."
done

if [ -z "$ZONA" ]; then
  echo
  echo "😕 Ahorita no hay GPU libre en ningún lugar de la lista."
  echo "   Vuelve a intentar en un rato (la disponibilidad cambia seguido)."
  exit 1
fi

echo
echo "Listo. Jarvis ya está entrenando en la nube (zona $ZONA)."
echo "Ver cómo va:   gcloud compute ssh jarvis --zone=$ZONA -- tail -f /opt/jarvis/entrenamiento.log"
echo "Apagarla:      gcloud compute instances stop jarvis --zone=$ZONA"
echo "Prenderla:     gcloud compute instances start jarvis --zone=$ZONA"
