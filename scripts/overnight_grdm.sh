#!/bin/bash

set -euo pipefail

cd /mnt/c/Master-Thesis-Prototype/master_prototype

PYTHON="$HOME/venvs/grdm/bin/python"

echo "$(date) Waiting for GRDM 50k"

while kill -0 61569 2>/dev/null
do
    sleep 60
done

echo "$(date) Restoring GRDM 50k"

"$PYTHON" src/restore_grdm_data_int.py \
    --orders 50000 \
    --seed 42 \
    --generation-seed 42 \
    --exp-name pilot_50000_linear_5000

echo "$(date) Starting GRDM Full"

mkdir -p results/grdm_int/orders_99441_seed_42

cd external/GRDM

/usr/bin/time -v "$PYTHON" -u main.py \
    ../../config/grdm_int/orders_99441_seed_42/config_linear_5000.json \
    --exp_name pilot_99441_linear_5000 \
    --seed 42 \
    --no_wandb \
    --train_batch_size 256 \
    --n_hops 1 \
    --num_neighbors -1 \
    > ../../results/grdm_int/orders_99441_seed_42/training.log 2>&1

cd ../..

echo "$(date) Restoring GRDM Full"

"$PYTHON" src/restore_grdm_data_int.py \
    --orders 99441 \
    --seed 42 \
    --generation-seed 42 \
    --exp-name pilot_99441_linear_5000

echo "$(date) GRDM queue completed"
