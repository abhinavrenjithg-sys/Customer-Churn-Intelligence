#!/usr/bin/env bash
# One-command setup for an Ubuntu 24.04 EC2 instance (t2.micro / t3.micro, free tier).
# Usage (on the instance):
#   git clone https://github.com/abhinavrenjithg-sys/Customer-Churn-Intelligence.git
#   cd Customer-Churn-Intelligence && bash deploy/setup_ec2.sh
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_USER="$(whoami)"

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
sudo apt-get install -y python3 python3-venv python3-pip git

echo "==> Creating virtual environment and installing dependencies"
python3 -m venv "$APP_DIR/.venv"
"$APP_DIR/.venv/bin/pip" install --upgrade pip
"$APP_DIR/.venv/bin/pip" install --no-cache-dir -r "$APP_DIR/requirements.txt"

echo "==> Running tests"
(cd "$APP_DIR" && "$APP_DIR/.venv/bin/python" -m pytest -q)

echo "==> Installing systemd service (auto-starts on boot, restarts on crash)"
sudo tee /etc/systemd/system/churn.service > /dev/null <<UNIT
[Unit]
Description=Customer Churn Intelligence Streamlit dashboard
After=network.target

[Service]
User=$APP_USER
WorkingDirectory=$APP_DIR
ExecStart=$APP_DIR/.venv/bin/streamlit run app.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT

sudo systemctl daemon-reload
sudo systemctl enable --now churn
sleep 5
sudo systemctl --no-pager status churn | head -5

PUBLIC_IP="$(curl -s --max-time 3 https://checkip.amazonaws.com || echo '<your-public-ip>')"
echo
echo "==> Done! Dashboard: http://${PUBLIC_IP}:8501"
echo "    (Make sure port 8501 is open in the instance's security group.)"
