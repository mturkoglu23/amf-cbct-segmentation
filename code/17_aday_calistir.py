"""
17_aday_calistir.py: Pilot betiği (13) bitince F1, F2, F3'ü sırayla eğitir ve her birini 16 ile değerlendirir (ham + MF kapısı).
Kullanım: python 17_aday_calistir.py <beklenecek_pid>
"""
import os, sys, time, subprocess
BASE = r"C:\Users\user\Desktop\amf_project\deneyler"; PY = r"C:\Users\user\anaconda3\envs\amf_seg\python.exe"
RES = r"D:\amf_deneyler\nnUNet_results"; LOG = os.path.join(BASE, "loglar", "kuyruk.log")
VAL = {"F1": r"Dataset505_AMFFK\AMF_nnUNet__nnUNetPlans__3d_fullres", "F2": r"Dataset505_AMFFK\AMF_nnUNet_MIL__nnUNetPlans__3d_fullres",
       "F3": r"Dataset501_AMF\AMF_nnUNet_MIL__nnUNetPlans__3d_fullres"}


def log(s): open(LOG, "a", encoding="utf-8").write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {s}\n")


pid = sys.argv[1]; log(f"ADAY: pilot bekleniyor pid={pid}")
while pid != "0" and pid in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout:
    time.sleep(60)
env = {**os.environ, "nnUNet_n_proc_DA": "16", "PYTHONIOENCODING": "utf-8"}
for k in ("F1", "F2", "F3"):
    subprocess.call([PY, os.path.join(BASE, "kod", "06_egitim_kuyrugu.py"), "--yontemler", k, "--katlar", "0"], env=env)
    v = os.path.join(RES, VAL[k], "fold_0", "validation")
    with open(os.path.join(BASE, "loglar", f"aday_{k}_degerlendirme.log"), "a", encoding="utf-8") as fo:
        rc = subprocess.call([PY, os.path.join(BASE, "kod", "16_kapili_degerlendir.py"), k, v], stdout=fo, stderr=subprocess.STDOUT, env=env,
                             cwd=os.path.join(BASE, "kod"))
    log(f"ADAY: {k} değerlendirme {'TAMAM' if rc == 0 else 'HATA rc=' + str(rc)}")
log("ADAY BİTTİ")
