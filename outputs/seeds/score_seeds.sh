#!/bin/bash
cd "$(dirname "$0")/../.."
until [ -f outputs/seeds/DONE ]; do sleep 60; done
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
C=outputs/comparison/seeds; mkdir -p $C
run() { "$@"; }
for s in 17 18 19; do
  ( python generate_pic.py --checkpoint outputs/seeds/pic_v2_scratch_s$s/best.pt --out $C/pic_v2_scratch_s$s --label pic_v2_scratch_s$s > $C/gen_pic_s$s.log 2>&1
    python score_quick.py $C/pic_v2_scratch_s$s > $C/score_pic_s$s.log 2>&1 ) &
  if [ $s != 17 ]; then
    ( python generate_direct_unet.py --checkpoint outputs/seeds/direct_unet_s$s/best.pt --out $C/direct_unet_s$s > $C/gen_direct_s$s.log 2>&1
      python score_quick.py $C/direct_unet_s$s > $C/score_direct_s$s.log 2>&1 ) &
  fi
  [ $s == 18 ] && wait
done
wait
echo SEED_SCORING_DONE > $C/DONE
