#!/bin/bash
set -eu
cd /dev/shm/geotaichi-pile-dense.Jc8pn7
export PYTHONPATH="$PWD/source-201m:$HOME/geotaichi-contained-h200.Wa74RY/source"
export TI_OFFLINE_CACHE_FILE_PATH="$PWD/cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
py="$HOME/geotaichi-contained-h200.Wa74RY/geotaichi/bin/python"
name=$1
shift
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$name.mem" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
"$py" -u source-201m/examples/mpdem/LevelSet/screw_pile/screw_pile_explicit.py --arch gpu --resolution h200 --output-dir "$name" "$@" > "$name.log" 2>&1 && code=0 || code=$?
echo "$code" > "$name.exit"
exit "$code"
