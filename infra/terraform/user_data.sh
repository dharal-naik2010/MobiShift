#!/bin/bash
# First-boot setup for MobiShift. cloud-init runs this once, as root.
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive

apt-get update
apt-get upgrade -y
apt-get install -y docker.io nginx
usermod -aG docker ubuntu
systemctl enable --now docker nginx

cat > /etc/nginx/sites-available/mobishift <<'EOF'
server {
    listen 80 default_server;
    server_name _;

    location / {
        proxy_pass http://127.0.0.1:8501;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 3600s;
    }
}
EOF
ln -sf /etc/nginx/sites-available/mobishift /etc/nginx/sites-enabled/mobishift
rm -f /etc/nginx/sites-enabled/default
nginx -t
systemctl reload nginx
