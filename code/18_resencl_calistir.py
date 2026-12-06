"""
18_resencl_calistir.py: F serisi bitince M7'yi (nnU-Net ResEnc-L, kat 0) çalıştırır.
1) Verilen süreci bekler. 2) Kısa deneme (2 epok): bellek ve hız kontrolü; başarısızsa durur.
3) 06 ile M7 eğitimi. 4) 16 ile değerlendirme (ham + MF kapısı).
Kullanım: python 18_resencl_calistir.py <beklenecek_pid | 0>
"""
import os, sys, time, subprocess, re, glob
BASE = r"C:\Users\user\Desktop\amf_project\deneyler"; PY = r"C:\Users\user\anaconda3\envs\amf_seg\python.exe"
LOG = os.path.join(BASE, "loglar", "kuyruk.log"); BASH = r"C:\Program Files\Git\bin\bash.exe"
VAL = r"D:\amf_deneyler\nnUNet_results\Dataset501_AMF\AMF_nnUNet__nnUNetResEncUNetLPlans__3d_fullres\fold_0\validation"


def log(s): open(LOG, "a", encoding="utf-8").write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {s}\n")


pid = sys.argv[1]; log(f"M7: F serisi bekleniyor pid={pid}")
while pid != "0" and pid in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout:
    time.sleep(60)
env = {**os.environ, "PLANS": "nnUNetResEncUNetLPlans", "PYTHONIOENCODING": "utf-8"}
r = subprocess.run([BASH, "kod/smoke.sh", "501", "3d_fullres", "SMOKE_AMF_nnUNet"], cwd=BASE, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
log(f"M7 KISA DENEME: {r.stdout.strip()}")
for d in glob.glob(r"D:\amf_deneyler\nnUNet_results\Dataset501_AMF\SMOKE_AMF_nnUNet__nnUNetResEncUNetLPlans__3d_fullres"):
    subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", d])
if "rc=0" not in r.stdout or " 0 traceback" not in r.stdout:
    log("M7: kısa deneme başarısız, eğitim başlatılmadı"); sys.exit(1)
env2 = {**os.environ, "nnUNet_n_proc_DA": "16", "PYTHONIOENCODING": "utf-8"}
subprocess.call([PY, os.path.join(BASE, "kod", "06_egitim_kuyrugu.py"), "--yontemler", "M7", "--katlar", "0"], env=env2)
with open(os.path.join(BASE, "loglar", "M7_degerlendirme.log"), "a", encoding="utf-8") as fo:
    rc = subprocess.call([PY, os.path.join(BASE, "kod", "16_kapili_degerlendir.py"), "M7", VAL], stdout=fo, stderr=subprocess.STDOUT, env=env2, cwd=os.path.join(BASE, "kod"))
log(f"M7: değerlendirme {'TAMAM' if rc == 0 else 'HATA rc=' + str(rc)}"); log("M7 BİTTİ")
