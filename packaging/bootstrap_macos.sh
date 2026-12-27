#!/bin/zsh
# Standalone macOS installer. Needs only the tools that ship with macOS.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PAYLOAD="${HERE}/payload"
if [[ ! -d "$PAYLOAD" ]]; then
  PAYLOAD="$(cd "$HERE/.." && pwd)"
fi

CACHE="${HOME}/Library/Caches/DroneDEM"
mkdir -p "$CACHE"

ARCH="$(uname -m)"
PYTHON_RELEASE="20261215"
PYTHON_VERSION="3.12.16"
if [[ "$ARCH" == "arm64" ]]; then
  TRIPLE="aarch64-apple-darwin"
else
  TRIPLE="x86_64-apple-darwin"
fi
ARCHIVE="cpython-${PYTHON_VERSION}+${PYTHON_RELEASE}-${TRIPLE}-install_only_stripped.tar.gz"
URL="https://github.com/astral-sh/python-build-standalone/releases/download/${PYTHON_RELEASE}/${ARCHIVE}"
PYTHON_HOME="${CACHE}/python-${PYTHON_VERSION}-${ARCH}"

echo "DroneDEM standalone installer"
echo "This installs a private Python and OpenMVS. conda is not required."
echo

if [[ ! -x "${PYTHON_HOME}/bin/python3" ]]; then
  echo "Downloading Python ${PYTHON_VERSION}..."
  curl -L --fail --retry 3 -o "${CACHE}/${ARCHIVE}" "$URL"
  rm -rf "$PYTHON_HOME"
  mkdir -p "$PYTHON_HOME"
  tar -xzf "${CACHE}/${ARCHIVE}" -C "$PYTHON_HOME" --strip-components 1
fi

PREFIX="${DRONEDEM_PREFIX:-$HOME/Applications/DroneDEM.app}"
echo "Installing into ${PREFIX}"
"${PYTHON_HOME}/bin/python3" "${PAYLOAD}/install.py" --standalone --payload "$PAYLOAD" --prefix "$PREFIX"

echo
echo "Checking the install..."
"${PREFIX}/Contents/Resources/venv/bin/python" \
  "${PREFIX}/Contents/Resources/app/check_install.py" --prefix "$PREFIX" --open

echo
echo "DroneDEM is ready. Open it from Applications, or run:"
echo "  open \"$PREFIX\""
