#!/bin/bash
# Crea la PÁGINA PÚBLICA de Jarvis: una máquina chica (sin GPU) siempre
# prendida, con un link https que cualquiera abre en el celular o la compu
# para platicar con Jarvis por voz o por texto.
#
# Córrelo en Cloud Shell o en Colab (después de autenticarte):
#     git clone https://github.com/angel-ttv/mileen.git; cd mileen/nube
#     bash charla_vm.sh
#
# Esta máquina NO entrena a Jarvis (eso lo hace la máquina "jarvis" con GPU).
# Usa una copia aparte de su cerebro (gs://CUBETA/charla/) que aprende un
# poquito de cada plática.
#
# Costo aproximado (e2-medium, us-central1): ~25 USD al mes de máquina,
# ~3.6 USD de la IP fija y ~2 USD de disco. Para que conteste más rápido:
#     TIPO=e2-standard-2 bash charla_vm.sh     (~50 USD al mes)
set -e
cd "$(dirname "$0")"

PROYECTO=$(gcloud config get-value project 2>/dev/null)
CUBETA=${CUBETA:-jarvis-cerebro-$PROYECTO}
ZONA=${ZONA:-us-central1-a}        # misma región que la cubeta: sin cobro extra
REGION=${ZONA%-*}
TIPO=${TIPO:-e2-medium}
echo "Proyecto: $PROYECTO | Zona: $ZONA | Máquina: $TIPO | Cubeta: $CUBETA"

# 1) IP fija, para que el link no cambie aunque la máquina se reinicie.
gcloud compute addresses create jarvis-charla-ip --region="$REGION" 2>/dev/null \
  || echo "La IP fija ya existía, sigo."
IP=$(gcloud compute addresses describe jarvis-charla-ip --region="$REGION" \
  --format="value(address)")
DOMINIO="${IP//./-}.sslip.io"     # nombre gratis que apunta a esa IP

# 2) Abrir la puerta web (80 y 443) solo para esta máquina.
gcloud compute firewall-rules create jarvis-charla-web \
  --allow=tcp:80,tcp:443 --target-tags=jarvis-charla 2>/dev/null \
  || echo "La regla del firewall ya existía, sigo."

# 3) La máquina.
if gcloud compute instances describe jarvis-charla --zone="$ZONA" >/dev/null 2>&1; then
  echo "Ya existe la máquina jarvis-charla. Para reiniciarla:"
  echo "  gcloud compute instances reset jarvis-charla --zone=$ZONA"
  exit 1
fi
gcloud compute instances create jarvis-charla \
  --zone="$ZONA" \
  --machine-type="$TIPO" \
  --image-project=debian-cloud --image-family=debian-12 \
  --boot-disk-size=20GB \
  --address="$IP" \
  --tags=jarvis-charla \
  --scopes=storage-rw,compute-rw \
  --metadata=cubeta="$CUBETA",dominio="$DOMINIO" \
  --metadata-from-file=startup-script=charla_inicio.sh

echo
echo "Listo. En unos 10 minutos Jarvis contesta en:"
echo "   https://$DOMINIO"
echo "Ver cómo va:  gcloud compute ssh jarvis-charla --zone=$ZONA -- tail -n 30 /opt/charla/charla.log"
echo "Apagarla:     gcloud compute instances stop jarvis-charla --zone=$ZONA"
echo "Prenderla:    gcloud compute instances start jarvis-charla --zone=$ZONA"
