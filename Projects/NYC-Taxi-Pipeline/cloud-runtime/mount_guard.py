"""Systemd Docker pre-start guard; never mounts or formats a device."""
import json
from pathlib import Path
from host_lifecycle import private
from runtime_guard import check_mount

if __name__ == "__main__":
    config = json.loads(private(Path("/etc/nyc-runtime/approved-launch.json")).read_text())
    check_mount(config["filesystem_uuid"], config["volume_id"])
