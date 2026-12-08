"""Emit the engine speed flags from config.yaml as one JSON line (E4.T2.M1).

PowerShell must not parse YAML (PLAN E4.T2.M1), so Start.ps1 runs this file
with the project venv python and ConvertFrom-Json-s the single stdout line.
The mapping mirrors config.yaml's speed section (DESIGN section 8):

- ``zac_device == "cpu"``  -> caller adds ``--zac-cpu`` (engine default with
  ``--gpu`` is already GPU, so the "gpu" value emits no flag);
- ``zac_threads`` as int   -> caller adds ``--zac-threads N``;
  ``null`` means the engine default (server default: 4 lanes) and emits nothing.

Exit codes: 0 on success; 1 when config.yaml fails to load (bad YAML, broken
schema) -- stderr carries the reason, stdout stays a single JSON line on 0.
"""
import json
import sys

from skyrimzonos.config import load_config


def main() -> int:
    try:
        cfg = load_config()
    except Exception as exc:  # config errors must reach Start.ps1 as exit 1
        print(f"engine_flags: config load failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "zac_cpu": cfg.speed.zac_device == "cpu",
        "zac_threads": cfg.speed.zac_threads,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
