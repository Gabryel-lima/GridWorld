#!/usr/bin/env bash
# Launch TensorBoard for the runs folder
LOGDIR=${1:-runs}
set -e

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
ROOT_DIR=$(cd -- "$SCRIPT_DIR/.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-"$ROOT_DIR/.venv/bin/python"}

if [ ! -x "$PYTHON_BIN" ]; then
	echo "ERRO: Python do ambiente virtual nao encontrado em $PYTHON_BIN"
	echo "Crie/ative o ambiente com: bash scripts/setup.sh"
	exit 1
fi

if ! "$PYTHON_BIN" -c "import pkg_resources" >/dev/null 2>&1; then
	echo "ERRO: setuptools/pkg_resources indisponivel ou incompativel neste ambiente."
	echo "Corrija com: \"$PYTHON_BIN\" -m pip install --upgrade 'setuptools<81'"
	exit 1
fi

"$PYTHON_BIN" -m tensorboard.main --logdir "$LOGDIR" --bind_all
