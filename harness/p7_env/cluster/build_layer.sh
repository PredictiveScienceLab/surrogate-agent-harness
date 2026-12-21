#!/bin/bash
# Build a per-case layer on the read-only shared environment: a venv that sees the base's packages
# (--system-site-packages) and adds the case's own with --no-deps. usage: build_layer.sh <case>   (run in p7-env/)
set -euo pipefail
case=$1; root=/scratch/gautschi/your-username/p7-env; cd $root
unset LD_LIBRARY_PATH PYTHONPATH
export PIP_CACHE_DIR=$root/.pip-cache TMPDIR=$root/tmp
[ -e py312-$case ] && { echo "py312-$case exists; refusing to overwrite"; exit 1; }
$root/py312/bin/python -m venv --system-site-packages py312-$case
py312-$case/bin/python -m pip install --disable-pip-version-check -q --no-deps -r layer-$case.txt
py312-$case/bin/python -m pip freeze --local > freeze-$case.txt; wc -l freeze-$case.txt
chmod -R a-w py312-$case
echo LAYER_DONE
