#!/bin/sh
# Runs before nginx starts (/docker-entrypoint.d): makes a self-signed certificate for localhost once and keeps
# it in the certs volume, so the browser exception stays valid across restarts. An existing certificate
# (for example a real one copied into the volume) is never replaced.
set -e
DIR=/etc/nginx/certs
if [ ! -s "$DIR/hydrolens.crt" ] || [ ! -s "$DIR/hydrolens.key" ]; then
  mkdir -p "$DIR"
  openssl req -x509 -newkey rsa:2048 -nodes -days 825 -subj "/CN=localhost/O=HydroLens" \
    -addext "subjectAltName=DNS:localhost,IP:127.0.0.1" \
    -keyout "$DIR/hydrolens.key" -out "$DIR/hydrolens.crt" 2>/dev/null
  chmod 600 "$DIR/hydrolens.key"
  echo "gen-cert: created a self-signed certificate for localhost"
fi
