"""
09_mednext_yeniden.py: M5 (MedNeXt) kat 0'ı düzeltilmiş eğitim sınıfıyla yeniden çalıştırır.
1) Verilen süreç (mevcut kuyruk) bitene kadar bekler. 2) Boş GPU'da batch 2 bellek/hız ölçer.
3) Hız kabul edilebilirse (< 1,2 sn/iterasyon) kuyruğu M5 kat 0 için başlatır; değilse durur ve kaydeder.
"""
import sys, time, subprocess, os
BASE = r"C:\Users\user\Desktop\amf_project\deneyler"; PY = r"C:\Users\user\anaconda3\envs\amf_seg\python.exe"
LOG = os.path.join(BASE, "loglar", "kuyruk.log")
def log(s):
    open(LOG, "a", encoding="utf-8").write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {s}\n")
pid = sys.argv[1]
log(f"M5 YENİDEN: bekleniyor pid={pid}")
while pid in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout:
    time.sleep(60)
bench = r'''
import torch, time
from nnunetv2.training.nnUNetTrainer.amf_trainers import AMF_MedNeXt
torch.backends.cudnn.benchmark = True
net = AMF_MedNeXt.build_network_architecture(None, None, 1, 3).cuda().train()
opt = torch.optim.AdamW(net.parameters(), 1e-3); sc = torch.amp.GradScaler(); x = torch.randn(2, 1, 160, 96, 160).cuda()
for i in range(10):
    if i == 4: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
    with torch.autocast("cuda", dtype=torch.float16): l = net(x).float().mean()
    sc.scale(l).backward(); sc.step(opt); sc.update(); opt.zero_grad()
torch.cuda.synchronize(); print(f"{(time.time()-t)/6:.3f} {torch.cuda.max_memory_allocated()/2**30:.1f}")
'''
r = subprocess.run([PY, "-c", bench], capture_output=True, text=True)
try:
    sit, mem = map(float, r.stdout.strip().split()[-2:])
except Exception:
    log(f"M5 YENİDEN: ölçüm HATA {r.stderr[-500:]}"); sys.exit(1)
log(f"M5 YENİDEN: ölçüm batch2+checkpoint {sit:.2f} sn/it, tepe bellek {mem:.1f} GB")
if sit > 1.2:
    log("M5 YENİDEN: hız kabul sınırının üstünde, başlatılmadı"); sys.exit(2)
env = os.environ.copy(); env["nnUNet_n_proc_DA"] = "16"
subprocess.call([PY, os.path.join(BASE, "kod", "06_egitim_kuyrugu.py"), "--yontemler", "M5", "--katlar", "0"], env=env)
