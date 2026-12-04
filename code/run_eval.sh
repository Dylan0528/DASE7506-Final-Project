#!/usr/bin/env bash
# Evaluate every trained checkpoint under the compute-matched protocol.
set -u
cd "$(dirname "$0")"
PY=${PY:-/c/python312/python}
N=${N:-200}
MAXN=${MAXN:-16}
BS=${BS:-16}
mkdir -p results figures
for tag in cot_s cot_m cot_l direct_m; do
  if [ -f "checkpoints/$tag.pt" ]; then
    echo "=== eval $tag ==="
    $PY -u src/eval_main.py --ckpt checkpoints/$tag.pt --out results/eval_$tag.json \
        --n_tasks $N --n_max $MAXN --batch_size $BS --temperature 0.5 --seed 7
  fi
done
echo "EVAL DONE"
