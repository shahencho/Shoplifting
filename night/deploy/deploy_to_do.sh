#!/usr/bin/env bash
# Deploys the night watch demo. Runs ON the shared droplet (do-deploy), inside ~/Shoplifting-night, as pm2 app
# "night-demo". Copied from fire/deploy/deploy_to_do.sh. Steady state, from the laptop:
#   git push origin night-demo
#   ssh do-deploy "bash ~/Shoplifting-night/night/deploy/deploy_to_do.sh"
# First-time setup: night/deploy/setup_droplet.sh (see night/deploy/README.md).
#
# Editing this script is safe: the whole file is parsed before main runs, and after the pull the
# script re-runs its new copy. SKIP_TESTS=1 skips the night/tests gate (emergencies only).
set -euo pipefail

BRANCH="${BRANCH:-night-demo}"
PY=night/.venv/bin/python
HEALTH_URL="http://127.0.0.1:8014/"

main() {
  cd "$(dirname "$0")/../.."    # repo root

  if [ "${1:-}" != "--pulled" ]; then
    echo "==> Fetching origin/$BRANCH"
    git fetch origin "$BRANCH"
    # Tracked files only. Gitignored files (night/.env, state/, data/, models/, outputs/, .venv/) are untouched.
    # Never `git clean` here: it would delete the linked Telegram chats, the saved camera and the test recordings.
    git checkout -q -f -B "$BRANCH" "origin/$BRANCH"
    echo "    at $(git log -1 --format='%h %s')"
    exec bash night/deploy/deploy_to_do.sh --pulled
  fi

  echo "==> Checking night/.env"
  if [ ! -s night/.env ]; then
    echo "FATAL: night/.env is missing or empty. Copy it up first (night/deploy/README.md)."
    exit 1
  fi
  for key in VLM_API_KEY TELEGRAM_BOT_TOKEN DEMO_PASSWORD; do
    if ! grep -Eq "^${key}=.+" night/.env; then
      echo "FATAL: $key is empty in night/.env (DEMO_PASSWORD is required here: the dashboard is on the internet)."
      exit 1
    fi
  done
  # Night has its own Telegram bot since 2026-12-25 (fire-demo runs on its own). Only one app may poll a bot
  # (409 Conflict), so refuse if night's token is the same as the fire demo's.
  tok() { grep '^TELEGRAM_BOT_TOKEN=' "$1" 2>/dev/null | head -1 | tr -d '\r' | cut -d= -f2-; }
  if [ -n "$(tok night/.env)" ] && [ "$(tok night/.env)" = "$(tok "$HOME/Shoplifting/fire/.env")" ]; then
    echo "FATAL: night/.env uses the fire demo's Telegram bot. Give night its own TELEGRAM_BOT_TOKEN."
    exit 1
  fi

  echo "==> Model weights and test recordings (not in git: copied up from the laptop)"
  [ -s night/models/yolo11n.pt ] || { echo "FATAL: night/models/yolo11n.pt missing (scp it up)"; exit 1; }
  echo "    test recordings: $(ls night/data/golden/*.mp4 2>/dev/null | wc -l) in night/data/golden"

  echo "==> Python venv"
  [ -x "$PY" ] || python3 -m venv night/.venv
  $PY -m pip install -q --upgrade pip
  # CPU-only torch first. Otherwise ultralytics pulls the CUDA build (~2.5 GB, no GPU here).
  $PY -m pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
  $PY -m pip install -q -r night/requirements.txt

  if [ "${SKIP_TESTS:-0}" != "1" ]; then
    echo "==> Tests (night/tests)"
    $PY -m pytest -q night/tests
  fi

  echo "==> Restarting night-demo (pm2)"
  pm2 startOrRestart night/deploy/ecosystem.config.js --update-env
  pm2 save > /dev/null

  echo "==> Verifying health"
  for attempt in $(seq 1 60); do
    if curl -fsS --max-time 5 "$HEALTH_URL" > /dev/null 2>&1; then
      echo "Deploy OK: dashboard answered (attempt $attempt)."
      exit 0
    fi
    sleep 1
  done
  echo "Deploy FAILED: no answer on $HEALTH_URL within 60 s. Check: pm2 logs night-demo --lines 100"
  exit 1
}

main "$@"
exit
