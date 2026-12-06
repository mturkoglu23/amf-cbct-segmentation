"""
10_oncelik_e1.py: E1'i öne almak için M5'i (MedNeXt) güvenli noktada duraklatır ve E1 bitince sürdürür.
1) M5 kat 0'ın checkpoint_latest.pth dosyası (epok 50) oluşunca M5 eğitim sürecini sonlandırır.
2) E1 kuyruğunun (verilen PID) bitmesini bekler.
3) M5 kuyruğunu yeniden başlatır; 06 betiği checkpoint_latest'i görüp --c ile kaldığı yerden devam eder.
Kullanım: python 10_oncelik_e1.py <m5_nnUNetv2_train_pid> <e1_kuyruk_pid>
"""
import os, sys, time, subprocess

BASE = r"C:\Users\user\Desktop\amf_project\deneyler"; PY = r"C:\Users\user\anaconda3\envs\amf_seg\python.exe"
CK = r"D:\amf_deneyler\nnUNet_results\Dataset501_AMF\AMF_MedNeXt__nnUNetPlans__3d_fullres\fold_0\checkpoint_latest.pth"
LOG = os.path.join(BASE, "loglar", "kuyruk.log")
m5_pid, e1_pid = sys.argv[1], sys.argv[2]


def log(s):
    open(LOG, "a", encoding="utf-8").write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {s}\n")


def alive(pid):
    return pid in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout


log("E1 ÖNCELİK: M5 epok 50 ara kaydı bekleniyor")
while not os.path.exists(CK) and alive(m5_pid):
    time.sleep(20)
time.sleep(60)  # kaydın tamamen yazılması için
if alive(m5_pid):
    subprocess.run(["taskkill", "/PID", m5_pid, "/T", "/F"], capture_output=True)
    log("E1 ÖNCELİK: M5 duraklatıldı (checkpoint_latest mevcut)")
while alive(e1_pid):
    time.sleep(60)
log("E1 ÖNCELİK: E1 kuyruğu bitti, M5 kaldığı yerden sürdürülüyor")
env = os.environ.copy(); env["nnUNet_n_proc_DA"] = "16"
subprocess.call([PY, os.path.join(BASE, "kod", "06_egitim_kuyrugu.py"), "--yontemler", "M5", "--katlar", "0"], env=env)
