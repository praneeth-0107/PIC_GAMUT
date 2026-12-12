#!/bin/bash
cd "$(dirname "$0")/../.."
R=outputs/nus/results; mkdir -p $R
python -P nus_eval.py --threads 4 --cameras Canon600D NikonD5200 SonyA57 OlympusEPL6 > $R/q1.log 2> $R/q1.err &
python -P nus_eval.py --threads 4 --cameras FujifilmXM1 PanasonicGX1 SamsungNX2000 Canon1DsMkIII > $R/q2.log 2> $R/q2.err &
wait
echo DONE > $R/DONE
