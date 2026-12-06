#!/usr/bin/env bash
set -euo pipefail
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "$project_root/../.venv-memt/bin/python" "$project_root/training/flow.py" "$@"
