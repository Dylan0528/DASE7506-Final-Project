#!/usr/bin/env bash
# Train all policy models sequentially. Override STEPS to change the budget.
set -u
cd "$(dirname "$0")"
PY=${PY:-/c/python312/python}
STEPS=${STEPS:-5000}
COMMON="--batch_size 128 --lr 1.2e-3 --block_size 192 --depths 2,3,4,5,6,7,8 --op_lo 10 --op_hi 999 --seed 0 --eval_every 1000"

echo "=== cot_s (0.35M) ==="
$PY -u src/train.py --fmt cot --n_layer 3 --n_head 4 --n_embd 96  --steps $STEPS $COMMON --tag cot_s  --out checkpoints/cot_s.pt  > logs/train_cot_s.log 2>&1
echo "=== cot_m (0.82M) ==="
$PY -u src/train.py --fmt cot --n_layer 4 --n_head 4 --n_embd 128 --steps $STEPS $COMMON --tag cot_m  --out checkpoints/cot_m.pt  > logs/train_cot_m.log 2>&1
echo "=== cot_l (2.25M) ==="
$PY -u src/train.py --fmt cot --n_layer 5 --n_head 6 --n_embd 192 --steps $STEPS $COMMON --tag cot_l  --out checkpoints/cot_l.pt  > logs/train_cot_l.log 2>&1
echo "=== direct_m (0.82M, no CoT) ==="
$PY -u src/train.py --fmt direct --n_layer 4 --n_head 4 --n_embd 128 --steps $STEPS $COMMON --tag direct_m --out checkpoints/direct_m.pt > logs/train_direct_m.log 2>&1
echo "ALL DONE"
