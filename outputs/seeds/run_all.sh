#!/bin/bash
# Extra seeds for review item 4: PIC-Gamut (five fields) from scratch with seeds 17-19,
# Direct U-Net with seeds 18-19 (seed 17 is the existing run). Same config otherwise.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for s in 17 18 19; do
  python train.py --config outputs/seeds/config_s$s.yaml --architecture pic_v2 --output-dir outputs/seeds/pic_v2_scratch_s$s > outputs/seeds/pic_v2_scratch_s$s.log 2>&1 &
done
for s in 18 19; do
  python train.py --config outputs/seeds/config_s$s.yaml --architecture direct_unet --output-dir outputs/seeds/direct_unet_s$s > outputs/seeds/direct_unet_s$s.log 2>&1 &
done
wait
echo ALL_SEED_RUNS_DONE
