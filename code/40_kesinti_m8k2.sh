#!/bin/bash
# 2026-12-03 kesintisi: M8 kat2 eğitimi bitmiş (checkpoint_final, epok 250), yalnız nnU-Net son doğrulaması yarım kaldı.
# Eğitim yeniden yapılmaz; yalnız --val çalıştırılır, ardından 36 ve 39 yeniden başlatılır.
cd /c/Users/user/Desktop/amf_project/deneyler
S=/c/Users/user/anaconda3/envs/amf_seg/Scripts
export nnUNet_raw='D:\amf_deneyler\nnUNet_raw' nnUNet_preprocessed='D:\amf_deneyler\nnUNet_preprocessed' nnUNet_results='D:\amf_deneyler\nnUNet_results' PYTHONIOENCODING=utf-8 nnUNet_n_proc_DA=16
echo "[$(date '+%Y-%m-%d %H:%M:%S')] KESİNTİ: M8 kat2 yalnız doğrulama (--val) başladı" >> loglar/kuyruk.log
$S/nnUNetv2_train.exe 501 3d_fullres 2 -tr AMF_nnUNet -p nnUNetResEncUNetMPlans --val > loglar/m8_kat2_val.log 2>&1
echo "[$(date '+%Y-%m-%d %H:%M:%S')] KESİNTİ: M8 kat2 doğrulama rc=$?" >> loglar/kuyruk.log
kod/39_f14_calistir.sh >> loglar/f14_calistir.out 2>&1 &
kod/36_bes_kat.sh >> loglar/5kat_calistir.out 2>&1
wait
