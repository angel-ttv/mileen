#!/bin/bash
# Esto corre SOLO dentro de la máquina "jarvis-charla" cada vez que prende.
# No lo corras tú: charla_vm.sh se lo pasa a la máquina.
#
# Qué hace:
#   1. Instala Python, numpy, flask y Caddy (el que pone el candado https).
#   2. Baja Mileen de GitHub y el cerebro de la plática de la cubeta.
#   3. Prende voz_jarvis.py para todos, detrás de https.
#   4. Cada 10 minutos sube a la cubeta lo que Jarvis aprendió platicando.

META=http://metadata.google.internal/computeMetadata/v1/instance/attributes
CUBETA=$(curl -s -H "Metadata-Flavor: Google" $META/cubeta)
DOMINIO=$(curl -s -H "Metadata-Flavor: Google" $META/dominio)
CASA=/opt/charla
CEREBRO=$CASA/cerebro
LOG=$CASA/charla.log
mkdir -p "$CEREBRO"
cd "$CASA"
echo "=== La página de Jarvis despertó: $(date) ===" >> "$LOG"

# 0) Mileen siempre al día (y este mismo script, si cambió en GitHub).
command -v git > /dev/null || { apt-get update -q; apt-get install -y -q git; } >> "$LOG" 2>&1
if [ -d mileen ]; then
  git -C mileen pull >> "$LOG" 2>&1
else
  git clone https://github.com/angel-ttv/mileen.git >> "$LOG" 2>&1
fi
if [ -z "$CHARLA_ACTUALIZADO" ] && [ -f mileen/nube/charla_inicio.sh ] \
   && ! cmp -s "$0" mileen/nube/charla_inicio.sh; then
  echo "(uso el charla_inicio.sh nuevo de GitHub)" >> "$LOG"
  export CHARLA_ACTUALIZADO=1
  exec bash mileen/nube/charla_inicio.sh
fi

# 1) Memoria de emergencia (swap de 4 GB): Jarvis ya tiene ~80 millones de
#    parámetros y al aprender casi llena los 4 GB de la máquina.
if [ ! -f /swapfile ]; then
  fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile >> "$LOG" 2>&1
  echo "/swapfile none swap sw 0 0" >> /etc/fstab
fi
swapon /swapfile 2>/dev/null

# Python propio y Caddy (solo la primera vez).
if [ ! -x "$CASA/venv/bin/python" ]; then
  apt-get update -q >> "$LOG" 2>&1
  apt-get install -y -q python3-venv python3-pip g++ debian-keyring \
    debian-archive-keyring apt-transport-https curl gpg >> "$LOG" 2>&1
  python3 -m venv "$CASA/venv" >> "$LOG" 2>&1
fi
PY="$CASA/venv/bin/python"
"$PY" -m pip install -q numpy flask ddgs >> "$LOG" 2>&1
if ! command -v caddy > /dev/null; then
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/gpg.key \
    | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt \
    > /etc/apt/sources.list.d/caddy-stable.list
  apt-get update -q >> "$LOG" 2>&1
  apt-get install -y -q caddy >> "$LOG" 2>&1
fi

# 2) Cerebro de la plática. La primera vez se copia del Jarvis que platica
#    (jarvis_platica.npz) y su tokenizador; después se usa el que ya aprendió
#    de la gente (gs://CUBETA/charla/).
if gcloud storage ls "gs://$CUBETA/charla/tokenizador.json" > /dev/null 2>&1; then
  gcloud storage rsync -r "gs://$CUBETA/charla" "$CEREBRO" >> "$LOG" 2>&1
else
  echo "Primera vez: copio a Jarvis para la plática." >> "$LOG"
  gcloud storage cp "gs://$CUBETA/jarvis/tokenizador.json" \
    "gs://$CUBETA/jarvis/jarvis_platica.npz" "$CEREBRO/" >> "$LOG" 2>&1
  gcloud storage rsync -r "$CEREBRO" "gs://$CUBETA/charla" >> "$LOG" 2>&1
fi

# Siempre tener también al Jarvis grande (jarvis_v0.npz): si el de la
# plática quedó con el tokenizador viejo, voz_jarvis.py usa este.
if [ ! -f "$CEREBRO/jarvis_v0.npz" ]; then
  gcloud storage cp "gs://$CUBETA/jarvis/jarvis_v0.npz" "$CEREBRO/" >> "$LOG" 2>&1
fi

# 3) https con Caddy: pide el candado solo y le pasa todo a Jarvis.
cat > /etc/caddy/Caddyfile <<EOF
$DOMINIO {
    reverse_proxy 127.0.0.1:5000
}
EOF
systemctl restart caddy >> "$LOG" 2>&1

# 4) Jarvis como servicio: si se cae, se vuelve a levantar solo.
cat > /etc/systemd/system/jarvis-charla.service <<EOF
[Unit]
Description=Pagina publica de Jarvis
After=network-online.target

[Service]
WorkingDirectory=$CASA/mileen
Environment=JARVIS_CARPETA=$CEREBRO
Environment=JARVIS_HOST=127.0.0.1
Environment=PORT=5000
Environment=JARVIS_APRENDER=1
Environment=JARVIS_PASOS_CHARLA=1
Environment=JARVIS_LOTE_CHARLA=1
Environment=JARVIS_PASOS_PREMIO=3
Environment=PYTHONUNBUFFERED=1
ExecStart=$PY voz_jarvis.py
Restart=always
RestartSec=5
StandardOutput=append:$LOG
StandardError=append:$LOG

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now jarvis-charla >> "$LOG" 2>&1
systemctl restart jarvis-charla >> "$LOG" 2>&1
echo "=== Jarvis contesta en https://$DOMINIO ===" >> "$LOG"

# 4b) Vigilante: cada 10 minutos revisa que la máquina de la GPU (jarvis)
#     siga entrenando y, si Google la apagó, la vuelve a prender.
#     Necesita permiso de Compute en esta máquina (scope compute-rw).
cat > /etc/systemd/system/jarvis-vigilante.service <<EOF
[Unit]
Description=Vigilante de la maquina de entrenamiento de Jarvis

[Service]
Type=oneshot
ExecStart=/bin/bash $CASA/mileen/nube/vigilante.sh
EOF
cat > /etc/systemd/system/jarvis-vigilante.timer <<EOF
[Unit]
Description=Revisar a Jarvis cada 10 minutos

[Timer]
OnBootSec=5min
OnUnitActiveSec=10min

[Install]
WantedBy=timers.target
EOF
systemctl daemon-reload
systemctl enable --now jarvis-vigilante.timer >> "$LOG" 2>&1

# 5) Respaldo cada 10 minutos de lo que aprendió (y el log, para verlo
#    sin entrar:  gcloud storage cat gs://CUBETA/charla.log | tail -n 30).
while true; do
  sleep 600
  gcloud storage rsync -r --exclude=".*\.tmp\.npz$" "$CEREBRO" "gs://$CUBETA/charla" > /dev/null 2>&1
  gcloud storage cp "$LOG" "gs://$CUBETA/charla.log" > /dev/null 2>&1
done
