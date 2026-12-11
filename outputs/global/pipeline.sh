#!/bin/bash
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
python generate_pic.py --checkpoint outputs/pic_v2/best.pt --out outputs/comparison/pic_v2_proj --label pic_v2 > outputs/pic_v2_proj_generate.log 2>&1
python score_quick.py outputs/comparison/global_chroma > outputs/global_chroma_score.log 2>&1
python fit_global_fields_nm.py > outputs/global_fields_nm.log 2>&1
python generate_pic.py --global-json outputs/global/global_fields.json --out outputs/comparison/global_fields --label global_fields > outputs/global_fields_generate.log 2>&1
python score_quick.py outputs/comparison/global_fields > outputs/global_fields_score.log 2>&1
python generate_pic.py --checkpoint outputs/best.pt --out outputs/comparison/pic_v1_proj --label pic_v1 > outputs/pic_v1_proj_generate.log 2>&1
echo PIPELINE_DONE > outputs/global/DONE
