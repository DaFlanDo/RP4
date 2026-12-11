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
      merge_logs: true,
      out_file: path.join(__dirname, "data", "rp4smart.out.log"),
      error_file: path.join(__dirname, "data", "rp4smart.err.log"),
    },
  ],
};
