"""
13_pilot_calistir.py: MedNeXt (M5) kuyruğu bitince pilotu otomatik yürütür.
1) Verilen süreç (M5 kuyruğu) bitene kadar bekler.
2) P0 ve P1'i eğitir (06_egitim_kuyrugu.py, kat 0).
3) Her kol için 12_pilot_cikarim.py: ROI tahmini, tam hacme yerleştirme, değerlendirme.
Kullanım: python 13_pilot_calistir.py <beklenecek_pid>
"""
import os, sys, time, subprocess
BASE = r"C:\Users\user\Desktop\amf_project\deneyler"; PY = r"C:\Users\user\anaconda3\envs\amf_seg\python.exe"
LOG = os.path.join(BASE, "loglar", "kuyruk.log")


def log(s): open(LOG, "a", encoding="utf-8").write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {s}\n")


pid = sys.argv[1]
log(f"PİLOT: M5 kuyruğu bekleniyor pid={pid}")
while pid in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout:
    time.sleep(60)
env = os.environ.copy(); env["nnUNet_n_proc_DA"] = "16"
subprocess.call([PY, os.path.join(BASE, "kod", "06_egitim_kuyrugu.py"), "--yontemler", "P0,P1", "--katlar", "0"], env=env)
for k in ("P0", "P1"):
    with open(os.path.join(BASE, "loglar", f"pilot_{k}_cikarim.log"), "a", encoding="utf-8") as fo:
        rc = subprocess.call([PY, os.path.join(BASE, "kod", "12_pilot_cikarim.py"), k], stdout=fo, stderr=subprocess.STDOUT,
                             env={**env, "PYTHONIOENCODING": "utf-8"})
    log(f"PİLOT: {k} çıkarım ve değerlendirme {'TAMAM' if rc == 0 else 'HATA rc=' + str(rc)}")
log("PİLOT BİTTİ")
