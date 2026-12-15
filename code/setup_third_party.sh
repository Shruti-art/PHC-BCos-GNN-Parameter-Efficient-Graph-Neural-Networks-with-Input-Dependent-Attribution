#!/usr/bin/env bash
# Helper code for setup_third_party.sh.
set -u
TP="$PHC_ROOT/experiments/third_party"
mkdir -p "$TP"
cd "$TP" || exit 2

clone () {   # name  url...
  local name="$1"; shift
  if [ -d "$name/.git" ]; then
    echo "  $name: already cloned ($(git -C "$name" log -1 --format='%h %cd' --date=short))"
    return 0
  fi
  for url in "$@"; do
    echo "  trying $url"
    if git clone --depth 1 -q "$url" "$name" 2>/dev/null; then
      echo "  $name: cloned from $url ($(git -C "$name" log -1 --format='%h %cd' --date=short))"
      return 0
    fi
  done
  echo "  $name: COULD NOT CLONE from any URL above"
  return 1
}

echo "=================================================================="
echo "1. FETCH"
echo "=================================================================="
command -v git >/dev/null || { echo "  git not found on this server"; exit 2; }
clone IDEA https://github.com/Esperanto-mega/IDEA.git
clone GraphSHAP-IQ https://github.com/FFmgll/GraphSHAP-IQ.git \
                   https://github.com/mmschlk/GraphSHAP-IQ.git

inspect () {
  local d="$1"
  [ -d "$d" ] || return
  echo ""
  echo "=================================================================="
  echo "INSPECT  $d"
  echo "=================================================================="
  echo "--- top-level ---"
  ls -la "$d" | head -40
  echo ""
  echo "--- every .py file (size) ---"
  find "$d" -name "*.py" -not -path "*/.git/*" -printf "%8s  %p\n" | sort -k2 | head -120
  echo ""
  echo "--- requirements / environment ---"
  for f in requirements.txt environment.yml environment.yaml setup.py pyproject.toml setup.cfg; do
    [ -f "$d/$f" ] && { echo "### $f"; head -60 "$d/$f"; }
  done
  echo ""
  echo "--- README (first 120 lines) ---"
  for f in README.md README.MD readme.md README.rst README; do
    [ -f "$d/$f" ] && { head -120 "$d/$f"; break; }
  done
  echo ""
  echo "--- classes and top-level functions ---"
  grep -rnE "^(class |def )" --include="*.py" "$d" | grep -v "/.git/" | head -150
  echo ""
  echo "--- argparse arguments (how their scripts are driven) ---"
  grep -rnE "add_argument\(" --include="*.py" "$d" | grep -v "/.git/" | head -120
  echo ""
  echo "--- how the GNN is called (what a model must look like to them) ---"
  grep -rnE "model\(|self\.model\(|gnn\(|\.forward\(" --include="*.py" "$d" | grep -v "/.git/" | head -40
  echo ""
  echo "--- checkpoints / pretrained artefacts they expect ---"
  grep -rnE "torch\.load|\.pt['\"]|\.pth['\"]|ckpt|checkpoint" --include="*.py" "$d" | grep -v "/.git/" | head -40
  echo ""
  echo "--- MessagePassing / edge-mask hooks (the thing these models lack) ---"
  grep -rnE "MessagePassing|set_masks|edge_mask|explain\s*=|_edge_mask" --include="*.py" "$d" | grep -v "/.git/" | head -40
}

inspect IDEA
inspect GraphSHAP-IQ

echo ""
echo "=================================================================="
echo "2. IF A CLONE FAILED"
echo "=================================================================="
cat <<'EOF'
  If github.com cannot be reached, download the repository as a ZIP,
    copy IDEA-main.zip into $PHC_ROOT/experiments/third_party/, then
    cd $PHC_ROOT/experiments/third_party && unzip -q IDEA-main.zip && mv IDEA-main IDEA
  and rerun this script; it will skip the fetch and inspect what is there.
EOF

