import math

import numpy as np
import pandas as pd
import pytest
import torch

from hc18.metrikler import hc_olcum, segmentasyon
from hc18.model import UNet, bce_dice_kaybi
from hc18.olcum import Elips, anotasyondan_elips, hc_mm, maskeden_elips
from hc18.veri import bol


def test_daire_cevresi():
    assert Elips(0, 0, 50, 50, 0).cevre() == pytest.approx(2 * math.pi * 50)


@pytest.mark.parametrize("aci", [0, 0.4, 1.5, 2.8])
def test_elips_geri_kazanimi(aci):
    e = Elips(400, 270, 200, 150, aci)
    for bulunan in (maskeden_elips(e.ciz((540, 800))), anotasyondan_elips(e.ciz((540, 800), 1))):
        assert bulunan.cevre() == pytest.approx(e.cevre(), rel=0.006)
        assert abs(math.sin(bulunan.aci - aci)) < 0.03


def test_kenarda_kesilen_bas():
    e = Elips(400, 100, 200, 150, 0)  # üst kısmı görüntü dışında
    assert maskeden_elips(e.ciz((540, 800))).cevre() == pytest.approx(e.cevre(), rel=0.01)


def test_bos_maske_nan():
    assert math.isnan(hc_mm(maskeden_elips(np.zeros((540, 800))), 0.1))


def test_metrikler():
    a, b = np.zeros((10, 10)), np.zeros((10, 10))
    a[:4], b[2:6] = 1, 1
    m = segmentasyon(a, b)
    assert (m["dice"], m["iou"], m["dogruluk"]) == pytest.approx((0.5, 1 / 3, 0.6))
    h = hc_olcum([103, 96, np.nan], [100, 100, 100])
    assert h["olculemeyen"] == 1
    assert (h["mae_mm"], h["rmse_mm"]) == pytest.approx((3.5, math.sqrt(12.5)))


def test_bolme_sizinti_yok():
    t = pd.DataFrame({"dosya": [f"{i}.png" for i in range(999)], "grup": [str(i // 2) for i in range(999)]})
    b = bol(t)
    assert (b.groupby("grup")["kume"].nunique() == 1).all()
    assert b["kume"].value_counts().to_dict() == {"egitim": 599, "test": 300, "dogrulama": 100}


def test_unet_bicim_ve_gradyan():
    m = UNet(4)
    x = torch.rand(2, 1, 64, 96)
    y = m(x)
    assert y.shape == x.shape
    bce_dice_kaybi(y, (x > 0.5).float()).backward()
    assert all(p.grad is not None for p in m.parameters())
