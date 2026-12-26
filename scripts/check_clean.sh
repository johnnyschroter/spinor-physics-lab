#!/usr/bin/env bash
# Pre-push repository hygiene gate for spinor-physics-lab.
# Blocks absolute local paths, cloud pod IDs/IPs, SSH/API keys, secrets,
# forbidden binary/cache directories, and any file larger than 5 MiB.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

FAIL=0
MAX_BYTES=$((5 * 1024 * 1024)) # 5 MiB

echo "=== Spinor Physics Lab Pre-Push Hygiene Gate ==="
echo "Scanning: $REPO_ROOT"

# 1. Block forbidden directories / binary artifacts
echo "[1/5] Checking for forbidden directories or binary artifacts..."
FORBIDDEN_PATHS="$(find . -maxdepth 4 \( \
    -name '.venv' -o -name 'venv' -o -name '__pycache__' -o -name '.inductor_cache' \
    -o -name '.local_watch_state' -o -name 'checkpoints' -o -name 'data' -o -name 'logs' \
    -o -name '*.pt' -o -name '*.pth' -o -name '*.bin' -o -name '*.ckpt' -o -name '*.safetensors' \
    -o -name '*.so' -o -name '*.dylib' -o -name '*.pyc' -o -name '*.pem' -o -name '*.key' \
    -o -name '.env' -o -name '.env.*' \
  \) -not -path './.git/*' -not -path './.git')"
if [[ -n "$FORBIDDEN_PATHS" ]]; then
  echo "FAIL: Forbidden artifacts/directories found:"
  echo "$FORBIDDEN_PATHS"
  FAIL=1
else
  echo "  PASS: No forbidden directories or binary/key artifacts."
fi

# 2. Block any file > 5 MiB (excluding .git)
echo "[2/5] Checking file size ceiling (<= 5 MiB)..."
LARGE_FILES="$(find . -type f -not -path './.git/*' -size +"${MAX_BYTES}"c)"
if [[ -n "$LARGE_FILES" ]]; then
  echo "FAIL: Files exceeding 5 MiB found:"
  echo "$LARGE_FILES"
  FAIL=1
else
  echo "  PASS: All files <= 5 MiB."
fi

# Helper: scan all text files (excluding .git, PNGs, and this script itself)
scan_pattern() {
  local label="$1"
  local regex="$2"
  local hits
  hits="$(grep -rnEI \
    --exclude-dir='.git' \
    --exclude='*.png' \
    --exclude='*.jpg' \
    --exclude='*.jpeg' \
    --exclude='*.pdf' \
    --exclude='check_clean.sh' \
    "$regex" . || true)"
  if [[ -n "$hits" ]]; then
    echo "FAIL [$label]:"
    echo "$hits" | head -n 30
    FAIL=1
  else
    echo "  PASS: $label"
  fi
}

# 3. Block absolute local paths
echo "[3/5] Scanning for absolute local filesystem paths..."
scan_pattern "Absolute local paths" '(/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+|/workspace/[A-Za-z0-9._-]+|/root/[A-Za-z0-9._-]+|C:\\Users\\)'

# 4. Block cloud pod IDs, RunPod references, and raw IPv4 host addresses
echo "[4/5] Scanning for cloud pod IDs, RunPod references, or raw IPs..."
scan_pattern "Cloud / RunPod IDs" '(runpod|apfjafhlf9i48g|zm3b2t2wtkdkil|43j2ikykj04jof|root@[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+)'
# Check IPv4 addresses (excluding common localhost/0.0.0.0)
IP_HITS="$(grep -rnEI \
  --exclude-dir='.git' \
  --exclude='*.png' \
  --exclude='*.pdf' \
  --exclude='check_clean.sh' \
  '(^|[^0-9.])((25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.){3}(25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])([^0-9.]|$)' . \
  | grep -vE '127\.0\.0\.1|0\.0\.0\.0' || true)"
if [[ -n "$IP_HITS" ]]; then
  echo "FAIL [Raw IPv4 addresses]:"
  echo "$IP_HITS" | head -n 20
  FAIL=1
else
  echo "  PASS: No raw IPv4 addresses."
fi

# 5. Block SSH keys, API keys, tokens, and stray personal emails
echo "[5/5] Scanning for SSH keys, API tokens, or stray secrets..."
scan_pattern "Private keys / API tokens" '(-----BEGIN [A-Z ]*PRIVATE KEY-----|ssh-rsa AAAA|ssh-ed25519 AAAA|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|rpa_[A-Za-z0-9]{16,}|jre9gf@virginia\.edu)'

echo "------------------------------------------------"
if [[ "$FAIL" -ne 0 ]]; then
  echo "HYGIENE GATE FAILED — fix all findings above before pushing!"
  exit 1
fi
echo "HYGIENE GATE PASSED (100% CLEAN)!"
exit 0
