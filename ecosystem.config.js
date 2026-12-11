const path = require("node:path");

module.exports = {
  apps: [
    {
      name: "rp4smart",
      cwd: __dirname,
      script: path.join(__dirname, ".venv", "bin", "python"),
      args: ["-m", "assistant"],
      interpreter: "none",
      exec_mode: "fork",
      instances: 1,
      autorestart: true,
      restart_delay: 4000,
      kill_timeout: 8000,
      out_file: "/dev/null",
      error_file: "/dev/null",
    },
  ],
};
