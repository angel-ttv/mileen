#!/bin/bash
# Crea la casa de Jarvis en Google Cloud: una máquina con GPU que entrena
# 24/7 y guarda su cerebro en una cubeta (Cloud Storage), no en tu Drive.
#
# Córrelo en Cloud Shell (el botón >_ arriba a la derecha en
# console.cloud.google.com):
#     git clone https://github.com/angel-ttv/mileen.git; cd mileen/nube
#     bash arrancar_vm.sh            (con GPU L4)
#     GPU=a100 bash arrancar_vm.sh   (con GPU A100, más rápida y más cara)
#
# La máquina es "Spot": cuesta mucho menos, pero Google la puede apagar
# cuando necesita la GPU. No pasa nada: Jarvis se guarda cada ronda y cuando
# la vuelves a prender sigue desde donde se quedó.
set -e
cd "$(dirname "$0")"

PROYECTO=$(gcloud config get-value project 2>/dev/null)
ZONA=${ZONA:-us-central1-a}
GPU=${GPU:-l4}
CUBETA=${CUBETA:-jarvis-cerebro-$PROYECTO}

if [ "$GPU" = "a100" ]; then
  TIPO=a2-highgpu-1g     # 1 A100 de 40 GB
else
  TIPO=g2-standard-8     # 1 L4 de 24 GB
fi

# Imagen de Google que ya trae CUDA (lo que necesita CuPy para usar la GPU).
IMAGEN=$(gcloud compute images list --project=deeplearning-platform-release \
  --no-standard-images --filter="family~^common-cu12" \
  --sort-by=~creationTimestamp --limit=1 --format="value(family)")
echo "Proyecto: $PROYECTO | GPU: $GPU ($TIPO) | Imagen: $IMAGEN | Cubeta: $CUBETA"

# 1) La cubeta donde vive el cerebro de Jarvis (si ya existe, la deja igual).
gcloud storage buckets create "gs://$CUBETA" --location=us-central1 2>/dev/null \
  || echo "La cubeta ya existía, sigo."

# 2) La máquina.
gcloud compute instances create jarvis \
  --zone="$ZONA" \
  --machine-type="$TIPO" \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --maintenance-policy=TERMINATE \
  --image-project=deeplearning-platform-release \
  --image-family="$IMAGEN" \
  --boot-disk-size=200GB \
  --scopes=storage-rw \
  --metadata=install-nvidia-driver=True,cubeta="$CUBETA" \
  --metadata-from-file=startup-script=inicio.sh

echo
echo "Listo. Jarvis ya está entrenando en la nube."
echo "Ver cómo va:   gcloud compute ssh jarvis --zone=$ZONA -- tail -f /opt/jarvis/entrenamiento.log"
echo "Apagarla:      gcloud compute instances stop jarvis --zone=$ZONA"
echo "Prenderla:     gcloud compute instances start jarvis --zone=$ZONA"
