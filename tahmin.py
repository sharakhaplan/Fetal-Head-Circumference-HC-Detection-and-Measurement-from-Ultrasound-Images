"""Eğitilmiş modelle tek görüntüden maske, elips ve HC."""
import cv2
import torch

from .model import UNet
from .olcum import maskeden_elips
from .veri import on_isle


def model_yukle(yol, cihaz="cpu"):
    kayit = torch.load(yol, map_location=cihaz, weights_only=True)
    model = UNet(kayit["taban"]).to(cihaz)
    model.load_state_dict(kayit["agirlik"])
    return model.eval()


@torch.no_grad()
def tahmin_et(model, goruntu):
    """(U-Net maskesi, elips) döndürür; ikisi de özgün görüntü koordinatlarındadır."""
    cihaz = next(model.parameters()).device
    x = torch.from_numpy(on_isle(goruntu))[None, None].to(cihaz)
    p = torch.sigmoid(model(x))[0, 0].cpu().numpy()
    h, w = goruntu.shape
    maske = (cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5).astype("uint8")
    return maske, maskeden_elips(maske)
