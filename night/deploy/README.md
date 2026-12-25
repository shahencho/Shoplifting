# Night watch demo on the DigitalOcean droplet

Same setup as the fire demo (`fire/deploy/README.md`), in its own checkout so the other demos are not touched.

```
laptop ──git push──► GitHub (night-demo) ◄──git fetch── droplet ~/Shoplifting-night
                                                         ├─ pm2: night-demo (python -m night.run_live, 127.0.0.1:8014)
browser / phone ──HTTPS──► nginx :443 night.alarmius.duckdns.org ┘
droplet ──► camera / test recording · OpenRouter (Qwen) · Telegram (fire's bot)      (all outbound)
```

**Telegram:** night reuses the fire demo's bot (agreed 2026-12-25). Only one program may use a bot at a time, so
while night-demo runs on the droplet: `fire-demo` stays stopped there, and `fire.run_live` / `night.run_live` with
that token must not run on the laptop. The deploy refuses to start if fire-demo is online.

## One-time setup (done 2026-12-25)

```bash
ssh do-deploy "NIGHT_DOMAIN=night.alarmius.duckdns.org bash -s" < night/deploy/setup_droplet.sh
scp night/.env do-deploy:Shoplifting-night/night/.env                     # VLM_*, TELEGRAM_BOT_TOKEN, DEMO_USER/PASSWORD
scp night/models/yolo11n.pt do-deploy:Shoplifting-night/night/models/
scp night/data/golden/*.mp4 do-deploy:Shoplifting-night/night/data/golden/   # the test recordings dropdown
ssh do-deploy "chmod 600 ~/Shoplifting-night/night/.env && bash ~/Shoplifting-night/night/deploy/deploy_to_do.sh"
```

Then open https://night.alarmius.duckdns.org, log in, link Telegram (QR) and pick a test recording or a camera.

## Every deploy after that

```bash
git push origin night-demo
ssh do-deploy "bash ~/Shoplifting-night/night/deploy/deploy_to_do.sh"
```

| Task | Command |
|---|---|
| Live log | `ssh do-deploy "pm2 logs night-demo"` |
| Restart / stop | `ssh do-deploy "pm2 restart night-demo"` / `pm2 stop night-demo` |
| New test recordings | add them to `night/data/golden_clips.csv` (git) and scp the mp4 to `night/data/golden/` |

A test recording never plays by itself after a restart; it waits for Play on the Live page.
