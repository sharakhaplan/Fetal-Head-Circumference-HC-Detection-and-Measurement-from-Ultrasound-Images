"""U-Net (Ronneberger ve ark., 2015): kodlayıcı, çözücü ve atlamalı bağlantılar."""
import torch
from torch import nn


def cift_evrisim(giris, cikis):
    return nn.Sequential(
        nn.Conv2d(giris, cikis, 3, padding=1, bias=False), nn.BatchNorm2d(cikis), nn.ReLU(inplace=True),
        nn.Conv2d(cikis, cikis, 3, padding=1, bias=False), nn.BatchNorm2d(cikis), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Tek kanallı görüntüden piksel başına 'fetal baş' logiti üretir.

    Girdi kenarları 16'nın katı olmalıdır (4 kez yarıya iner).
    """

    def __init__(self, taban=16):
        super().__init__()
        k = [taban * 2 ** i for i in range(5)]
        self.kodlayici = nn.ModuleList([cift_evrisim(g, c) for g, c in zip([1] + k[:-1], k)])
        self.havuz = nn.MaxPool2d(2)
        self.yukari = nn.ModuleList([nn.ConvTranspose2d(k[i + 1], k[i], 2, stride=2) for i in range(3, -1, -1)])
        self.cozucu = nn.ModuleList([cift_evrisim(2 * k[i], k[i]) for i in range(3, -1, -1)])
        self.cikis = nn.Conv2d(k[0], 1, 1)

    def forward(self, x):
        atlamalar = []
        for i, blok in enumerate(self.kodlayici):
            x = blok(x if i == 0 else self.havuz(x))
            atlamalar.append(x)
        atlamalar.pop()  # en derin katman darboğazdır, atlama değildir
        for yukari, blok in zip(self.yukari, self.cozucu):
            x = blok(torch.cat([atlamalar.pop(), yukari(x)], 1))  # atlamalı bağlantı
        return self.cikis(x)


def bce_dice_kaybi(logit, hedef):
    """BCE piksel sınıflamasını, Dice terimi maske örtüşmesini iyileştirir."""
    bce = nn.functional.binary_cross_entropy_with_logits(logit, hedef)
    p = torch.sigmoid(logit)
    kesisim = (p * hedef).sum((1, 2, 3))
    dice = (2 * kesisim + 1) / (p.sum((1, 2, 3)) + hedef.sum((1, 2, 3)) + 1)
    return bce + 1 - dice.mean()
