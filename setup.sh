#!/bin/bash
# Fetch the opponents, their weights and build the bot. Needs git, curl, Rust and uv.
set -euo pipefail
cd "$(dirname "$0")"
get_repo() { [ -d "vendor/$2" ] || git clone -q "https://github.com/$1" "vendor/$2"; git -C "vendor/$2" checkout -q "$3"; }
mkdir -p vendor weights/adp weights/wp
get_repo kwai/DouZero DouZero 718a5c920bf3361e34178a38f3b80458e176b351
get_repo ysyms/HyperDou HyperDou 3fb4eb91e401f375e9550fdd7de6428371aa7f7e
# DouZero's official download link is dead (404). This mirror is byte-identical to a second, unrelated one we compared.
M=https://raw.githubusercontent.com/girgle/DouZero_For_New_HLDDZ/HEAD/baselines
for k in adp:ADP wp:WP; do for p in landlord landlord_up landlord_down; do
  f=weights/${k%%:*}/$p.ckpt; [ -s "$f" ] || curl -fsSL -o "$f" "$M/douzero_${k##*:}/$p.ckpt"
done; done
[ -s weights/hyperdou_net.pt ] || curl -fsSL -o weights/hyperdou_net.pt https://huggingface.co/ysyms/HyperDou/resolve/main/hyperdou_net_v1.0_bf16.pt
shasum -a 256 -c weights.sha256
[ -d .venv ] || uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python torch==2.16.0 numpy==2.6.0 maturin==1.17.3 gitpython==3.2.1
export VIRTUAL_ENV="$PWD/.venv"
(cd vendor/HyperDou && "$VIRTUAL_ENV/bin/maturin" develop --release)
(cd bot && "$VIRTUAL_ENV/bin/maturin" develop --release)
.venv/bin/python arena/check_rules.py 200
