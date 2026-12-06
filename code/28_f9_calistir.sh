#!/bin/bash
cd /c/Users/user/Desktop/amf_project/deneyler
export nnUNet_raw='D:\amf_deneyler\nnUNet_raw' nnUNet_preprocessed='D:\amf_deneyler\nnUNet_preprocessed' nnUNet_results='D:\amf_deneyler\nnUNet_results' PYTHONIOENCODING=utf-8
/c/Users/user/anaconda3/envs/amf_seg/Scripts/nnUNetv2_predict.exe -i 'D:\amf_deneyler\aday\F6_girdi\k0' -o 'D:\amf_deneyler\aday\F9_M1olasilik' -d 501 -c 2d -tr AMF_nnUNet -f 0 -chk checkpoint_final.pth --save_probabilities > loglar/F9_M1_tahmin.log 2>&1 || exit 1
cd kod && /c/Users/user/anaconda3/envs/amf_seg/python.exe -u 28_f9_topluluk.py > ../loglar/F9_topluluk.log 2>&1
echo rc=$?; grep -av "^\s*$" ../loglar/F9_topluluk.log | grep -v tamam | tail -4
