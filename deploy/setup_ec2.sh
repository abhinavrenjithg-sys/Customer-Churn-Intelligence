#!/usr/bin/env bash
# One-command setup for an Ubuntu 24.04 EC2 instance (t2.micro / t3.micro, free tier).
# Starts two systemd services:
#   churn-dashboard  -> Streamlit dashboard on port 8501
#   churn-api        -> FastAPI REST API on port 8000 (docs at /docs)
#
# Usage (on the instance):
#   git clone https://github.com/abhinavrenjithg-sys/Customer-Churn-Intelligence.git
#   cd Customer-Churn-Intelligence && bash deploy/setup_ec2.sh
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_USER="$(whoami)"
VENV="$APP_DIR/.venv"

echo "==> Adding 2 GB swap (free-tier instances only have 1 GB RAM)"
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

echo "==> Installing system packages"
sudo apt-get update -y
sudo apt-get install -y python3 python3-venv python3-pip git curl

echo "==> Creating virtual environment and installing dependencies"
python3 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install --no-cache-dir -r "$APP_DIR/requirements-dev.txt"

echo "==> Running test suite (deployment stops here if anything fails)"
(cd "$APP_DIR" && MPLBACKEND=Agg "$VENV/bin/python" -m pytest -q)

install_service() {
  local name="$1" description="$2" exec_start="$3"
  sudo tee "/etc/systemd/system/${name}.service" > /dev/null <<UNIT
[Unit]
Description=${description}
After=network.target

[Service]
User=${APP_USER}
WorkingDirectory=${APP_DIR}
Environment=MPLBACKEND=Agg
ExecStart=${exec_start}
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT
}

echo "==> Installing systemd services (auto-start on boot, restart on crash)"
install_service churn-dashboard "Customer Churn Intelligence dashboard" "$VENV/bin/streamlit run app.py"
install_service churn-api "Customer Churn Intelligence REST API" "$VENV/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1"

sudo systemctl daemon-reload
sudo systemctl enable --now churn-dashboard churn-api

echo "==> Waiting for services to become healthy"
for i in $(seq 1 30); do
  if curl -fs localhost:8000/health > /dev/null && curl -fs localhost:8501/_stcore/health > /dev/null; then
    break
  fi
  sleep 2
done
curl -fs localhost:8000/health && echo
curl -fs localhost:8501/_stcore/health && echo

PUBLIC_IP="$(curl -s --max-time 3 https://checkip.amazonaws.com || echo '<your-public-ip>')"
echo
echo "==> Done!"
echo "    Dashboard: http://${PUBLIC_IP}:8501"
echo "    API docs:  http://${PUBLIC_IP}:8000/docs"
echo "    (Open ports 8501 and 8000 in the instance's security group.)"
