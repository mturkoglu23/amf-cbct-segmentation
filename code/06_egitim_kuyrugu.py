"""
06_egitim_kuyrugu.py: altı yöntem × 5 kat eğitimini sırayla yürütür; kesilirse kaldığı yerden devam eder.
Sıra: önce bütün yöntemlerin kat 0'ı (erken süre ölçümü ve ilk karşılaştırma), sonra kat 1–4.
Her işin sonunda nnU-Net, o katın doğrulama hastalarını tahmin eder (fold_k/validation): kat-dışı tahminler.
Kayıt: loglar/kuyruk.log, loglar/<yontem>_kat<k>.log, loglar/sureler.csv
Kullanım: python 06_egitim_kuyrugu.py [--yontemler M1,M2,...] [--katlar 0,1,2,3,4]
Tek kuyruk, tek GPU, sıralı (paralel çalıştırma ölçümde verimsiz bulundu: 3B epok 52 sn → 150 sn).
--bekle-pid: verilen süreç bitene kadar bekler (devam eden bir eğitimle çakışmamak için).
"""
import os, sys, time, subprocess, argparse, csv, datetime

BASE = r"C:\Users\user\Desktop\amf_project\deneyler"
ENV = os.environ.copy()
ENV.update({"nnUNet_raw": r"D:\amf_deneyler\nnUNet_raw", "nnUNet_preprocessed": r"D:\amf_deneyler\nnUNet_preprocessed",
            "nnUNet_results": r"D:\amf_deneyler\nnUNet_results", "nnUNet_n_proc_DA": os.environ.get("nnUNet_n_proc_DA", "12"), "PYTHONIOENCODING": "utf-8"})
SCRIPTS = r"C:\Users\user\anaconda3\envs\amf_seg\Scripts"
# kod: (dataset, configuration, trainer)
YONTEM = {
    "M1": ("501", "2d", "AMF_nnUNet"),
    "M2": ("501", "3d_fullres", "AMF_nnUNet"),
    "M3": ("501", "2d", "AMF_SMPUNet"),
    "M4": ("502", "2d", "AMF_SMPUNet"),
    "M5": ("501", "3d_fullres", "AMF_MedNeXt"),
    "M6": ("501", "3d_fullres", "AMF_SwinUNETR"),
    "M3E": ("501", "2d", "AMF_SMPUNet_YalnizEtiketli"),  # ek analiz E1
    "P0": ("503", "3d_fullres", "AMF_nnUNet"),  # pilot: MF merkezli ROI, görüntü
    "P1": ("504", "3d_fullres", "AMF_nnUNet"),  # pilot: ROI + MF önseli
    "F1": ("505", "3d_fullres", "AMF_nnUNet"),      # aday: bölge tabanlı foramen kompleksi (MF∪AMF) + AMF
    "F2": ("505", "3d_fullres", "AMF_nnUNet_MIL"),  # aday: F1 + bileşen MIL terimi
    "F3": ("501", "3d_fullres", "AMF_nnUNet_MIL"),  # ablasyon: M2 + bileşen MIL terimi
    "M7": ("501", "3d_fullres", "AMF_nnUNet", "nnUNetResEncUNetLPlans"),  # ek referans: nnU-Net ResEnc-L (Isensee 2024)
    "M8": ("501", "3d_fullres", "AMF_nnUNet", "nnUNetResEncUNetMPlans"),  # ek referans: nnU-Net ResEnc-M (Isensee 2024); M7 ertelendi
    "F4": ("501", "3d_fullres", "AMF_nnUNet_MIL005"),  # aday: F3 + MIL ağırlığı 0,05
    "F10": ("501", "3d_fullres", "AMF_nnUNet_MIL005_AMFOdak"),  # aday: F4 + AMF odaklı yama örneklemesi (q=0,5)
    "F5": ("505", "3d_fullres", "AMF_nnUNet_MIL005"),  # aday: F1 (bölge tabanlı) + MIL ağırlığı 0,05
}
DSNAME = {"501": "Dataset501_AMF", "502": "Dataset502_AMF25D", "503": "Dataset503_AMFROI", "504": "Dataset504_AMFROIMF", "505": "Dataset505_AMFFK"}


def plans(m):
    return YONTEM[m][3] if len(YONTEM[m]) > 3 else "nnUNetPlans"


def fold_dir(m, k):
    d, c, t = YONTEM[m][:3]
    return os.path.join(ENV["nnUNet_results"], DSNAME[d], f"{t}__{plans(m)}__{c}", f"fold_{k}")


def done(m, k):
    f = fold_dir(m, k)
    return os.path.exists(os.path.join(f, "checkpoint_final.pth")) and os.path.exists(os.path.join(f, "validation", "summary.json"))


def log(s):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {s}"
    print(line, flush=True)
    open(os.path.join(BASE, "loglar", "kuyruk.log"), "a", encoding="utf-8").write(line + "\n")


def run(m, k):
    d, c, t = YONTEM[m][:3]
    resume = os.path.exists(os.path.join(fold_dir(m, k), "checkpoint_latest.pth"))
    cmd = [os.path.join(SCRIPTS, "nnUNetv2_train.exe"), d, c, str(k), "-tr", t, "-p", plans(m)] + (["--c"] if resume else [])
    log(f"BAŞLA {m} kat{k} {' '.join(cmd[1:])}")
    t0 = time.time()
    with open(os.path.join(BASE, "loglar", f"{m}_kat{k}.log"), "a", encoding="utf-8") as fo:
        rc = subprocess.call(cmd, env=ENV, stdout=fo, stderr=subprocess.STDOUT)
    dt = (time.time() - t0) / 3600
    log(f"{'BİTTİ' if rc == 0 and done(m, k) else 'HATA rc=' + str(rc)} {m} kat{k} {dt:.2f} saat")
    with open(os.path.join(BASE, "loglar", "sureler.csv"), "a", newline="") as fo:
        csv.writer(fo).writerow([m, k, round(dt, 3), rc, datetime.datetime.now().isoformat(timespec="seconds")])
    return rc == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--yontemler", default="M1,M2,M3,M4,M5,M6"); ap.add_argument("--katlar", default="0,1,2,3,4")
    ap.add_argument("--bekle-pid", type=int, default=None)
    a = ap.parse_args()
    if a.bekle_pid:
        log(f"BEKLE pid={a.bekle_pid}")
        while str(a.bekle_pid) in subprocess.run(["tasklist", "/FI", f"PID eq {a.bekle_pid}", "/NH"], capture_output=True, text=True).stdout:
            time.sleep(60)
    ms, ks = a.yontemler.split(","), [int(x) for x in a.katlar.split(",")]
    for k in ks:
        for m in ms:
            if done(m, k): log(f"ATLA (tamam) {m} kat{k}"); continue
            run(m, k)
    log("KUYRUK BİTTİ")
