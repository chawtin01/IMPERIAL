#!/bin/bash
# IMPERIAL server brain for an Oracle Cloud "Always Free" Ampere VM (Ubuntu 24.04, 4 OCPU, 24 GB).
# Paste this whole file into "Initialization script" when creating the instance.
# It installs llama.cpp, downloads Opal's brain, and serves it over HTTPS.
#
# >>> Change this to your own secret key before pasting (letters and numbers only).
# >>> The app needs the same key. <<<
OPAL_KEY="change-me-to-a-long-secret"

# The brain to run. Qwen3 8B (about 5 GB) is a good balance of speed and cleverness.
MODEL_URL="https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf"
MODEL_URL_BACKUP="https://huggingface.co/bartowski/Qwen_Qwen3-8B-GGUF/resolve/main/Qwen_Qwen3-8B-Q4_K_M.gguf"

set -euxo pipefail
exec > >(tee /var/log/opal-setup.log) 2>&1

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y build-essential cmake git curl caddy iptables-persistent unattended-upgrades

# Install security updates automatically, restarting at 4am if an update needs it.
cat > /etc/apt/apt.conf.d/52opal-upgrades <<APT
APT::Periodic::Update-Package-Lists "1";
APT::Periodic::Unattended-Upgrade "1";
Unattended-Upgrade::Automatic-Reboot "true";
Unattended-Upgrade::Automatic-Reboot-Time "04:00";
APT

# Open the web ports (Oracle's Ubuntu image blocks them by default).
iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
netfilter-persistent save

# Build llama.cpp's server.
useradd --system --create-home --home-dir /opt/opal opal || true
git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/opal/llama.cpp
cmake -S /opt/opal/llama.cpp -B /opt/opal/llama.cpp/build -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build /opt/opal/llama.cpp/build -j"$(nproc)" --target llama-server

# Download the brain.
mkdir -p /opt/opal/models
curl -L --fail --retry 5 -o /opt/opal/models/brain.gguf "$MODEL_URL" \
  || curl -L --fail --retry 5 -o /opt/opal/models/brain.gguf "$MODEL_URL_BACKUP"
chown -R opal:opal /opt/opal

cat > /etc/systemd/system/opal.service <<UNIT
[Unit]
Description=Opal brain (llama.cpp server)
After=network-online.target

[Service]
User=opal
# --mlock keeps the brain in memory: faster replies, and the server never looks idle to Oracle.
LimitMEMLOCK=infinity
ExecStart=/opt/opal/llama.cpp/build/bin/llama-server -m /opt/opal/models/brain.gguf --host 127.0.0.1 --port 8080 --api-key ${OPAL_KEY} --jinja -c 8192 -t $(nproc) --alias opal --mlock
Restart=always

[Install]
WantedBy=multi-user.target
UNIT
# Keep-alive: Oracle can reclaim free servers that sit idle for a week, so ask Opal
# a tiny question every 6 hours.
cat > /etc/systemd/system/opal-keepalive.service <<UNIT
[Unit]
Description=Keep Opal's server active

[Service]
Type=oneshot
ExecStart=/usr/bin/curl -s -o /dev/null -H "Authorization: Bearer ${OPAL_KEY}" -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Say hi /no_think"}],"max_tokens":16}' http://127.0.0.1:8080/v1/chat/completions
UNIT
cat > /etc/systemd/system/opal-keepalive.timer <<UNIT
[Unit]
Description=Keep Opal's server active every 6 hours

[Timer]
OnBootSec=30min
OnUnitActiveSec=6h

[Install]
WantedBy=timers.target
UNIT

systemctl daemon-reload
systemctl enable --now opal opal-keepalive.timer

# HTTPS with a free automatic certificate, using the public IP as a sslip.io name.
PUBLIC_IP="$(curl -s https://api.ipify.org)"
cat > /etc/caddy/Caddyfile <<CADDY
${PUBLIC_IP}.sslip.io {
	header Access-Control-Allow-Origin "*"
	header Access-Control-Allow-Headers "Authorization, Content-Type"
	header Access-Control-Allow-Methods "GET, POST, OPTIONS"
	@preflight method OPTIONS
	respond @preflight 204
	reverse_proxy 127.0.0.1:8080 {
		header_down -Access-Control-Allow-Origin
		flush_interval -1
	}
}
CADDY
systemctl restart caddy

echo "Opal is ready at https://${PUBLIC_IP}.sslip.io"
