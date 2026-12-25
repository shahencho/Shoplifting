// pm2 process for the night watch demo on the shared droplet (next to theft, faces, fire & co).
// Started / restarted by night/deploy/deploy_to_do.sh. Logs: pm2 logs night-demo
// The camera / test recording comes from the dashboard (night/state/), so no --source here.
const path = require("path");

module.exports = {
  apps: [{
    name: "night-demo",
    cwd: path.resolve(__dirname, "../.."),
    script: "night/.venv/bin/python",
    args: "-m night.run_live --host 127.0.0.1 --port 8014",
    interpreter: "none",
    env: {
      PYTHONUNBUFFERED: "1",
      TZ: "Asia/Yerevan",          // event and alert times; only this process, the server stays on UTC
    },
    max_memory_restart: "1200M",   // shared 4 GB box: never starve the other apps
    restart_delay: 5000,
  }],
};
