#!/bin/bash
# Pipeline B: sRGB input with an ACR-like edit (contrast, saturation, vibrance), unedited Adobe RGB reference.
cd "$(dirname "$0")/../.."
R=outputs/nus/results_B; mkdir -p $R
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
python -P nus_eval.py --pipelines B --out $R --threads 6 --cameras SonyA57 Canon600D SamsungNX2000 OlympusEPL6 > $R/h1.log 2> $R/h1.err &
python -P nus_eval.py --pipelines B --out $R --threads 6 --cameras FujifilmXM1 NikonD5200 PanasonicGX1 Canon1DsMkIII > $R/h2.log 2> $R/h2.err &
wait
echo DONE > $R/DONE
