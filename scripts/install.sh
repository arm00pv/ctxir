#!/usr/bin/env sh
# One-command installer / updater for `ctxir` (Python universal abi3 wheel or standalone Rust binaries).
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/arm00pv/ctxir/main/scripts/install.sh | sh
#   GITHUB_TOKEN=... sh scripts/install.sh --version v0.7.0
set -eu

REPO="${CTXIR_REPO:-arm00pv/ctxir}"
VERSION="${CTXIR_VERSION:-latest}"
PYTHON_BIN="${PYTHON:-python3}"

while [ $# -gt 0 ]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --repo) REPO="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [ "$VERSION" = "latest" ]; then
  API_URL="https://api.github.com/repos/${REPO}/releases/latest"
else
  API_URL="https://api.github.com/repos/${REPO}/releases/tags/${VERSION}"
fi

echo "Fetching ctxir release metadata from ${API_URL}..."
AUTH_HEADER=""
if [ -n "${GITHUB_TOKEN:-}" ]; then
  AUTH_HEADER="Authorization: Bearer ${GITHUB_TOKEN}"
elif [ -n "${GH_TOKEN:-}" ]; then
  AUTH_HEADER="Authorization: Bearer ${GH_TOKEN}"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

if [ -n "$AUTH_HEADER" ]; then
  curl -fsSL -H "Accept: application/vnd.github+json" -H "$AUTH_HEADER" "$API_URL" -o "$TMP_DIR/release.json"
else
  curl -fsSL -H "Accept: application/vnd.github+json" "$API_URL" -o "$TMP_DIR/release.json"
fi

WHEEL_INFO="$("$PYTHON_BIN" - "$TMP_DIR/release.json" <<'PY'
import json, platform, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
assets = data.get("assets", [])
os_name = platform.system().lower()
needle = "macosx" if os_name == "darwin" else "manylinux"
chosen = next((a for a in assets if a["name"].endswith(".whl") and needle in a["name"].lower()), None)
if chosen is None:
    chosen = next((a for a in assets if a["name"].endswith(".tar.gz")), None)
if chosen is None:
    sys.exit("No compatible wheel or sdist asset found in release")
print(chosen["name"])
print(chosen["url"])
print(chosen["browser_download_url"])
PY
)"

ASSET_NAME="$(echo "$WHEEL_INFO" | sed -n '1p')"
ASSET_API_URL="$(echo "$WHEEL_INFO" | sed -n '2p')"
ASSET_DL_URL="$(echo "$WHEEL_INFO" | sed -n '3p')"

echo "Downloading ${ASSET_NAME}..."
if [ -n "$AUTH_HEADER" ]; then
  curl -fsSL -H "Accept: application/octet-stream" -H "$AUTH_HEADER" "$ASSET_API_URL" -o "$TMP_DIR/$ASSET_NAME"
else
  curl -fsSL "$ASSET_DL_URL" -o "$TMP_DIR/$ASSET_NAME"
fi

"$PYTHON_BIN" -m pip install --upgrade "$TMP_DIR/$ASSET_NAME"
echo "Installed ctxir successfully! Verify with: ctxir --help"
