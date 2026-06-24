#!/usr/bin/env bash

set -e

PYTHON_BIN="python3.11"
REQUIRED_PYTHON_VERSION="3.11.2"

echo "Building environments..."

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Error: $PYTHON_BIN was not found."
    exit 1
fi

INSTALLED_VERSION="$("$PYTHON_BIN" --version 2>&1 | awk '{print $2}')"

if [[ "$INSTALLED_VERSION" != "$REQUIRED_PYTHON_VERSION" ]]; then
    echo "Error: Python $REQUIRED_PYTHON_VERSION is required."
    echo "Found: Python $INSTALLED_VERSION"
    exit 1
fi

create_venv() {
    local venv_dir="$1"
    local requirements_file="$2"

    if [[ ! -f "$requirements_file" ]]; then
        echo "Error: $requirements_file was not found."
        exit 1
    fi

    echo "Creating $venv_dir with Python $INSTALLED_VERSION..."

    "$PYTHON_BIN" -m venv "$venv_dir"

    "$venv_dir/bin/python" -m pip install --upgrade pip
    "$venv_dir/bin/python" -m pip install -r "$requirements_file"

    echo "$venv_dir created successfully."
}

create_venv "ermc-py-venv-cpu" "requirements-cpu.txt"
create_venv "ermc-py-venv-gpu" "requirements-gpu.txt"

mkdir -p ERMC/Results
mkdir -p ERMC/Figures

echo "Generating build files done!"