#!/usr/bin/env bash
#SBATCH --job-name=fed2rc-pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=23:55:00
#SBATCH --output=pilot-broadwell-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
pilot_python=${FED2RC_PYTHON:-.venv/bin/python}
if [[ ! -x "$pilot_python" ]]; then
    echo "Python environment missing: $pilot_python" >&2
    exit 1
fi
exec "$pilot_python" -u code/hpc_pilot.py "$@"
