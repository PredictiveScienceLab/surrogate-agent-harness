#!/bin/bash -l
set -uo pipefail
cd /scratch/gautschi/your-username/p7-env
module load conda/2025.09
conda create -y -q -p $PWD/py312 python=3.12 pip 2>&1 | tail -3
export PIP_CACHE_DIR=$PWD/.pip-cache TMPDIR=$PWD/tmp; mkdir -p $TMPDIR
./py312/bin/python -m pip install --disable-pip-version-check -q -r req.txt 2>&1 | tail -8
./py312/bin/python --version
./py312/bin/python -m pip freeze > freeze.txt; wc -l freeze.txt
JAX_PLATFORMS=cpu ./py312/bin/python -c "import jax,numpy,scipy,optax,equinox,flax,exponax,sklearn,h5py;import jax_plugins.xla_cuda12 as p;print(\"import ok\",jax.__version__,numpy.__version__)"
echo BUILD_DONE
