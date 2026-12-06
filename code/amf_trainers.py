"""
amf_trainers.py: PROTOKOL.md §3–4'teki altı yöntemin nnU-Net v2 eğitim sınıfları.
Bu dosya nnunetv2/training/nnUNetTrainer/ altına kopyalanır (kod/03_ortam_hazirla.py).
Ortak: 250 epok × 250 iterasyon, nnU-Net veri akışı, artırma, Dice+CE kaybı, çıkarım.
"""
import numpy as np
import torch
from torch import nn
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler

EPOCHS = 250


class AMF_nnUNet(nnUNetTrainer):
    """M1 (2d) ve M2 (3d_fullres): nnU-Net varsayılanı, yalnızca epok sayısı 250."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device); self.num_epochs = EPOCHS


class AMF_nnUNet_1000ep(nnUNetTrainer):
    """Bütçe duyarlılık kontrolü (M2, tek kat)."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device); self.num_epochs = 1000


class _NoDS(nnUNetTrainer):
    """Tek çıkışlı ağlar için ortak taban: derin denetim kapalı, AdamW + poly."""
    LR, WD = 1e-3, 1e-5

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = EPOCHS; self.enable_deep_supervision = False; self.initial_lr = self.LR; self.weight_decay = self.WD

    def set_deep_supervision_enabled(self, enabled: bool):
        pass

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.network.parameters(), lr=self.initial_lr, weight_decay=self.weight_decay)
        return opt, PolyLRScheduler(opt, self.initial_lr, self.num_epochs)


class AMF_SMPUNet(_NoDS):
    """M3 / M4: U-Net + ResNet-34 kodlayıcı (ImageNet). Kanal sayısı veriden gelir (1 → M3, 5 → M4)."""
    LR, WD = 3e-4, 1e-4

    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels, num_output_channels,
                                   enable_deep_supervision=True):
        import segmentation_models_pytorch as smp
        return smp.Unet(encoder_name="resnet34", encoder_weights="imagenet", in_channels=num_input_channels,
                        classes=num_output_channels)


class AMF_MedNeXt(_NoDS):
    """M5: MedNeXt-S k3 (MONAI; init_filters 32, çekirdek 3). AdamW lr 1e-3.
    Ortak yama (160×96×160) ve batch 2 tek geçişte belleğe sığsın diye her MedNeXt bloğunda gradient
    checkpointing kullanılır (yalnızca eğitimde; sonucu değiştirmez).
    İLK DENEME HATALIYDI (13.11.2026): batch iki yarıya bölünerek gradyan biriktirildi; batch Dice her yarıda ayrı
    hesaplandığı için etiketsiz yamalar "boş tahmin"i ödüllendirdi ve eğitim çöktü. O koşu arşivlendi, sonuçları kullanılmaz."""
    LR, WD = 1e-3, 1e-5

    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels, num_output_channels,
                                   enable_deep_supervision=True):
        from torch.utils.checkpoint import checkpoint
        from monai.networks.nets import MedNeXt
        from monai.networks.blocks.mednext_block import MedNeXtBlock
        net = MedNeXt(spatial_dims=3, in_channels=num_input_channels, out_channels=num_output_channels,
                      init_filters=32, kernel_size=3, deep_supervision=False)
        for m in net.modules():
            if isinstance(m, MedNeXtBlock):
                def fw(x, f=m.forward, mod=m):
                    return checkpoint(f, x, use_reentrant=False) if (mod.training and torch.is_grad_enabled()) else f(x)
                m.forward = fw
        return net


class AMF_SwinUNETR(_NoDS):
    """M6: SwinUNETR (MONAI, feature_size 48, sıfırdan). AdamW lr 1e-4. Bellek için gradient checkpointing
    (sonucu değiştirmez, yalnızca belleği azaltır)."""
    LR, WD = 1e-4, 1e-5

    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels, num_output_channels,
                                   enable_deep_supervision=True):
        from monai.networks.nets import SwinUNETR
        return SwinUNETR(in_channels=num_input_channels, out_channels=num_output_channels, feature_size=48, spatial_dims=3,
                         use_checkpoint=True)


class AMF_SMPUNet_YalnizEtiketli(AMF_SMPUNet):
    """Ek analiz E1: M3 ile aynı ağ ve ayarlar; tek fark eğitimde YALNIZCA etiketli kesitlerin kullanılması.
    nnU-Net 2B yükleyicisinde ön plan aşırı örneklemesi %100 yapılır: her örnek, AMF veya MF içeren bir kesitten
    ve etiketli bir vokselin çevresinden alınır (M3'te bu oran %33, kalanı rastgele kesit).
    Değerlendirme diğer yöntemlerle AYNI: hacmin tamamı (bütün kesitler)."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.oversample_foreground_percent = 1.0


# ---------------------------------------------------------------------------
# Aday modeller (F serisi, 15.11.2026; PROTOKOL.md "Aday modeller" bölümü)
# ---------------------------------------------------------------------------
from scipy import ndimage as _ndi

MIL_AGIRLIK = 0.2  # CATMIL (arXiv 2604.08015) ile aynı; ayarlanmadı


class _BilesenMIL(nn.Module):
    """Temel kayba bileşen düzeyi geri çağırma (MIL) terimi ekler.
    Her gerçek AMF bileşeni k için: -log(max_{v in C_k} p_AMF(v)). Yalnızca en yüksek çözünürlüklü çıktıda.
    Bölge tabanlı eğitimde p_AMF = sigmoid(AMF bölgesi), aksi halde softmax(AMF sınıfı)."""
    def __init__(self, temel, bolge: bool, amf_kanal: int, agirlik: float = MIL_AGIRLIK):
        super().__init__(); self.temel, self.bolge, self.k, self.w = temel, bolge, amf_kanal, agirlik
        self._s = np.ones((3, 3, 3))

    def forward(self, output, target):
        l = self.temel(output, target)
        o = (output[0] if isinstance(output, (list, tuple)) else output).float()
        t = target[0] if isinstance(target, (list, tuple)) else target
        p = torch.sigmoid(o[:, self.k]) if self.bolge else torch.softmax(o, 1)[:, self.k]
        m = (t[:, self.k] > 0.5) if self.bolge else (t[:, 0] == self.k)
        mc = m.detach().cpu().numpy(); terimler = []
        for b in range(mc.shape[0]):
            if not mc[b].any(): continue
            lab, n = _ndi.label(mc[b], self._s)
            labt = torch.from_numpy(lab).to(p.device)
            for i in range(1, n + 1):
                terimler.append(-torch.log(p[b][labt == i].max().clamp_min(1e-6)))
        if terimler:
            l = l + self.w * torch.stack(terimler).mean()
        return l


class AMF_nnUNet_MIL(nnUNetTrainer):
    """F2/F3: nnU-Net 3B + bileşen MIL terimi. Veri kümesi bölge tabanlıysa (505) AMF bölgesi kanal 1, değilse sınıf 1."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device); self.num_epochs = EPOCHS

    def _build_loss(self):
        temel = super()._build_loss()
        return _BilesenMIL(temel, bolge=self.label_manager.has_regions, amf_kanal=1)


class AMF_nnUNet_MIL005(AMF_nnUNet_MIL):
    """F4: F3 ile aynı, MIL ağırlığı 0,05 (F3'te 0,2). Ayar fold-0 doğrulamasına bakılarak seçildi (keşifsel)."""
    def _build_loss(self):
        temel = nnUNetTrainer._build_loss(self)
        return _BilesenMIL(temel, bolge=self.label_manager.has_regions, amf_kanal=1, agirlik=0.05)


# ---- F10: AMF'ye yönelik yama örneklemesi ----
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader as _nnDL
import nnunetv2.training.nnUNetTrainer.nnUNetTrainer as _trmod


class _AMFOdakliDL(_nnDL):
    """Ön plan zorunlu yamalarda, hastada AMF (sınıf 1) varsa q olasılıkla AMF merkezli yama seçer; kalan durumda nnU-Net'in
    olağan (sınıflar arasında eşit) seçimi geçerlidir. q=0,5 ile AMF merkezli yama payı yaklaşık %25'ten %37,5'e çıkar."""
    q_amf = 0.5

    def get_bbox(self, data_shape, force_fg, class_locations, overwrite_class=None, verbose=False):
        if force_fg and overwrite_class is None and class_locations is not None and 1 in class_locations \
                and len(class_locations[1]) > 0 and np.random.rand() < self.q_amf:
            overwrite_class = 1
        return super().get_bbox(data_shape, force_fg, class_locations, overwrite_class, verbose)


class AMF_nnUNet_MIL005_AMFOdak(AMF_nnUNet_MIL005):
    """F10: F4 ile aynı (MIL 0,05) + AMF'ye yönelik yama örneklemesi (q=0,5)."""
    def get_dataloaders(self):
        eski = _trmod.nnUNetDataLoader; _trmod.nnUNetDataLoader = _AMFOdakliDL
        try:
            return super().get_dataloaders()
        finally:
            _trmod.nnUNetDataLoader = eski
