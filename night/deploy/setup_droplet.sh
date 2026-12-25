#!/usr/bin/env bash
# One-time setup of the night watch demo on the SHARED droplet (do-deploy). Safe to re-run.
# Run from the laptop (repo root), after the DuckDNS name points to the droplet:
#   ssh do-deploy "NIGHT_DOMAIN=night.alarmius.duckdns.org bash -s" < night/deploy/setup_droplet.sh
#
# Additive only: its own clone ~/Shoplifting-night (branch night-demo; fire, theft and faces have their own
# checkouts), one nginx site + its certbot certificate, a daily clean-up. Does NOT upgrade packages, touch the
# firewall or restart other apps. Does not create night/.env or start the app: see night/deploy/README.md.
set -euo pipefail

main() {
  REPO_URL="${REPO_URL:-https://github.com/shahencho/Shoplifting.git}"
  BRANCH="${BRANCH:-night-demo}"
  APP_DIR="$HOME/Shoplifting-night"
  NIGHT_DOMAIN="${NIGHT_DOMAIN:?set NIGHT_DOMAIN, e.g. NIGHT_DOMAIN=night.alarmius.duckdns.org}"
  SITE=/etc/nginx/sites-available/night-demo

  echo "==> Packages (only what is missing)"
  export DEBIAN_FRONTEND=noninteractive
  apt-get install -yq --no-upgrade python3-venv libglib2.0-0 ffmpeg

  echo "==> Repo $APP_DIR ($BRANCH)"
  if [ ! -d "$APP_DIR/.git" ]; then
    git clone --branch "$BRANCH" "$REPO_URL" "$APP_DIR"
  fi
  mkdir -p "$APP_DIR/night/models" "$APP_DIR/night/data/golden"

  echo "==> nginx site $NIGHT_DOMAIN -> 127.0.0.1:8014"
  if [ ! -f "$SITE" ]; then      # certbot edits the site later; never overwrite it on a re-run
    sed "s/NIGHT_DOMAIN/$NIGHT_DOMAIN/" "$APP_DIR/night/deploy/nginx-night-demo.conf" > "$SITE"
    ln -sf "$SITE" /etc/nginx/sites-enabled/night-demo
  fi
  nginx -t
  systemctl reload nginx

  echo "==> HTTPS certificate (certbot, like the other sites)"
  if certbot certificates 2>/dev/null | grep -q "Domains: $NIGHT_DOMAIN"; then
    echo "    already have one"
  else
    my_ip=$(curl -fsS --max-time 5 https://api.ipify.org)
    dns_ip=$(getent hosts "$NIGHT_DOMAIN" | awk '{print $1}' | head -1)
    if [ "$dns_ip" != "$my_ip" ]; then
      echo "!! $NIGHT_DOMAIN resolves to '${dns_ip:-nothing}', not $my_ip. Fix it at duckdns.org, then re-run."
      exit 2
    fi
    certbot --nginx -d "$NIGHT_DOMAIN" --non-interactive --redirect
  fi

  echo "==> Daily clean-up: event folders older than 14 days"
  cat > /etc/cron.daily/night-demo-cleanup <<EOC
#!/bin/sh
find $APP_DIR/night/outputs/live -mindepth 1 -maxdepth 3 -path '*/events/*' -type d -mtime +14 -exec rm -rf {} + 2>/dev/null
exit 0
EOC
  chmod 755 /etc/cron.daily/night-demo-cleanup

  echo
  echo "Setup done. Dashboard (after the first deploy): https://$NIGHT_DOMAIN"
  echo "Next: copy night/.env, night/models/yolo11n.pt and night/data/golden/*.mp4 up, then:"
  echo "      bash $APP_DIR/night/deploy/deploy_to_do.sh"
}

main "$@"
exit
