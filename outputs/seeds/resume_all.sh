#!/bin/bash
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for s in 17 18 19; do
  python train.py --config outputs/seeds/config_s$s.yaml --architecture pic_v2 --output-dir outputs/seeds/pic_v2_scratch_s$s --resume outputs/seeds/pic_v2_scratch_s$s/last.pt >> outputs/seeds/pic_v2_scratch_s$s.log 2>&1 &
done
for s in 18 19; do
  python train.py --config outputs/seeds/config_s$s.yaml --architecture direct_unet --output-dir outputs/seeds/direct_unet_s$s --resume outputs/seeds/direct_unet_s$s/last.pt >> outputs/seeds/direct_unet_s$s.log 2>&1 &
done
wait
echo ALL_SEED_RUNS_DONE > outputs/seeds/DONE
