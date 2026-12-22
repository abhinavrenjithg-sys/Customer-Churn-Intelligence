#!/usr/bin/env bash
# Puts the dashboard and API behind Caddy with an automatic HTTPS certificate.
# Run after setup_ec2.sh, once the domain's A record points at this server and ports 80 and 443 are open.
#
# Usage:  bash deploy/setup_https.sh churn.example.com
#   https://<domain>/          -> dashboard
#   https://<domain>/api/docs  -> API docs
set -euo pipefail

DOMAIN="${1:?Usage: setup_https.sh <domain>}"
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "==> Installing Caddy"
sudo apt-get update -y
sudo apt-get install -y caddy

echo "==> Moving the apps to local-only ports"
sudo mkdir -p /etc/systemd/system/churn-dashboard.service.d /etc/systemd/system/churn-api.service.d
sudo rm -f /etc/systemd/system/churn-dashboard.service.d/port.conf
sudo tee /etc/systemd/system/churn-dashboard.service.d/local.conf > /dev/null <<UNIT
[Service]
Environment=STREAMLIT_SERVER_ADDRESS=127.0.0.1
Environment=STREAMLIT_SERVER_PORT=8501
UNIT
sudo tee /etc/systemd/system/churn-api.service.d/local.conf > /dev/null <<UNIT
[Service]
ExecStart=
ExecStart=${APP_DIR}/.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1 --root-path /api
UNIT

echo "==> Configuring Caddy for ${DOMAIN}"
sudo tee /etc/caddy/Caddyfile > /dev/null <<CADDY
${DOMAIN} {
	encode gzip
	redir /api /api/docs
	handle_path /api/* {
		reverse_proxy 127.0.0.1:8000
	}
	handle {
		reverse_proxy 127.0.0.1:8501
	}
}
CADDY
sudo caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile

sudo systemctl daemon-reload
sudo systemctl restart churn-dashboard churn-api
sudo systemctl enable caddy
sudo systemctl restart caddy

echo "==> Waiting for HTTPS"
for _ in $(seq 1 30); do
  if curl -fs "https://${DOMAIN}/api/health" > /dev/null 2>&1; then break; fi
  sleep 3
done
curl -fsS "https://${DOMAIN}/api/health" && echo
curl -fsS "https://${DOMAIN}/_stcore/health" && echo
echo "==> Done! https://${DOMAIN}  and  https://${DOMAIN}/api/docs"
