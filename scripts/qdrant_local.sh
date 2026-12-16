#!/usr/bin/env bash
# Run a local Qdrant server without Docker (official static build, checksum-verified).
# Data lives in .qdrant-server/storage (git-ignored). Listens on 127.0.0.1 only.
#   scripts/qdrant_local.sh          # download if needed, then run in the foreground
# Then set QDRANT_URL=http://127.0.0.1:6333 in .env. To move an existing embedded store over:
#   python manage.py rag_copy_store --to-url http://127.0.0.1:6333
set -euo pipefail
VERSION=v1.20.4
SHA256=fedecfafd69993441912f779323b8a016145c05ec00feafc13ca71984c09fe38  # x86_64 musl build
DIR="$(cd "$(dirname "$0")/.." && pwd)/.qdrant-server"
mkdir -p "$DIR/storage" "$DIR/snapshots"
if [ ! -x "$DIR/qdrant" ]; then
  tmp="$(mktemp -d)"
  curl -fsSL -o "$tmp/qdrant.tar.gz" \
    "https://github.com/qdrant/qdrant/releases/download/$VERSION/qdrant-x86_64-unknown-linux-musl.tar.gz"
  echo "$SHA256  $tmp/qdrant.tar.gz" | sha256sum -c -
  tar -xzf "$tmp/qdrant.tar.gz" -C "$tmp" qdrant
  mv "$tmp/qdrant" "$DIR/qdrant"
  rm -rf "$tmp"
fi
export QDRANT__SERVICE__HOST=127.0.0.1 QDRANT__SERVICE__HTTP_PORT=6333 QDRANT__SERVICE__GRPC_PORT=6334
export QDRANT__STORAGE__STORAGE_PATH="$DIR/storage" QDRANT__STORAGE__SNAPSHOTS_PATH="$DIR/snapshots"
export QDRANT__TELEMETRY_DISABLED=true
cd "$DIR"  # Qdrant drops marker files in its working directory
exec ./qdrant
