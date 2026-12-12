#!/bin/bash
# Critical 3 / Important 4, second round: both numerical fixes (stable CIEDE2000 square roots and
# the floored Adobe RGB encoding in models/display_model.py). Train five- and four-field
# PIC-Gamut from scratch (seed 17), then generate and score the ten test images at full resolution.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
S=outputs/stable; C=outputs/comparison/stable2; mkdir -p $C
job() { # config name
  if [ -f "$S/$2/last.pt" ]; then python train.py --config $1 --architecture pic_v2 --output-dir $S/$2 --resume $S/$2/last.pt >> $S/$2.log 2>&1
  else python train.py --config $1 --architecture pic_v2 --output-dir $S/$2 >> $S/$2.log 2>&1; fi
  python generate_pic.py --checkpoint $S/$2/best.pt --out $C/$2 --label $2 > $C/gen_$2.log 2>&1
  python score_quick.py $C/$2 > $C/score_$2.log 2>&1
}
job $S/config_fix.yaml fix2_s17 &
job $S/config_fix_nohue.yaml nohue2_s17 &
wait
echo DONE > $C/DONE
