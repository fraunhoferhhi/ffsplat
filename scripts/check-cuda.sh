#!/usr/bin/env bash
set -eu

selected=$1
nvcc_path=$(command -v nvcc || true)
detected=$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9]*\.[0-9]*\),.*/\1/p')
echo "CUDA requested: ${selected:-not set}; nvcc: ${nvcc_path:-not found} (${detected:-unknown})"

case "$selected" in
    12.[89]|12.[1-9][0-9]) extra="cu12" ;;
    13.[0-9]*) extra="cu13" ;;
    *)
        echo "ffsplat requires CUDA 12.8 or newer; configured toolkits are 12.x (from 12.8) and 13.x."
        echo "Select an installed toolkit with make install CUDA=12.9 or CUDA=13.4."
        exit 1
        ;;
esac

home_version=$detected
if [ -n "${CUDA_HOME:-}" ]; then
    home_version=$("$CUDA_HOME/bin/nvcc" --version 2>/dev/null | sed -n 's/.*release \([0-9]*\.[0-9]*\),.*/\1/p')
    echo "CUDA_HOME: $CUDA_HOME (${home_version:-nvcc not found})"
fi

if [ "$detected" != "$selected" ] || [ "$home_version" != "$selected" ]; then
    echo "CUDA toolkit mismatch; stopping before uv installs dependencies."
    echo "Select the toolkit in this shell (adjust the path to your installation):"
    echo "  export CUDA_HOME=/usr/local/cuda-$selected"
    echo '  export PATH="$CUDA_HOME/bin:$PATH"'
    echo '  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"'
    echo '  hash -r'
    echo "  make install CUDA=$selected"
    echo "If that toolkit is absent, use a CUDA $selected development container."
    exit 1
fi

echo "CUDA $selected toolkit matches; selecting the $extra extra."
