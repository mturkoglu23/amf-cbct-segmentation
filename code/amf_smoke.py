# Kısa deneme (smoke) eğitimleri: 2 epok × 10 iterasyon. Sonuçlar kullanılmaz.
import torch
from nnunetv2.training.nnUNetTrainer.amf_trainers import AMF_nnUNet, AMF_SMPUNet, AMF_MedNeXt, AMF_SwinUNETR
def _mk(base):
    class S(base):
        def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
            super().__init__(plans, configuration, fold, dataset_json, device); self.num_epochs = 2; self.num_iterations_per_epoch = 10; self.num_val_iterations_per_epoch = 5
        def perform_actual_validation(self, *a, **k):
            pass  # kısa denemede tam hacim doğrulaması atlanır
    S.__name__ = "SMOKE_" + base.__name__; return S
SMOKE_AMF_nnUNet = _mk(AMF_nnUNet); SMOKE_AMF_SMPUNet = _mk(AMF_SMPUNet)
SMOKE_AMF_MedNeXt = _mk(AMF_MedNeXt); SMOKE_AMF_SwinUNETR = _mk(AMF_SwinUNETR)
from nnunetv2.training.nnUNetTrainer.amf_trainers import AMF_nnUNet_MIL, AMF_nnUNet_MIL005, AMF_nnUNet_MIL005_AMFOdak
SMOKE_AMF_nnUNet_MIL = _mk(AMF_nnUNet_MIL)
SMOKE_AMF_nnUNet_MIL005 = _mk(AMF_nnUNet_MIL005)
SMOKE_AMF_nnUNet_MIL005_AMFOdak = _mk(AMF_nnUNet_MIL005_AMFOdak)
