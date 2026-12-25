"""HC18 veri setinin okunması, bölünmesi ve artırılması."""
from pathlib import Path
import re

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .olcum import anotasyondan_elips

BOYUT = (384, 256)  # model girdisi (genişlik, yükseklik); özgün görüntü 800x540


def tablo_oku(veri_dizini) -> pd.DataFrame:
    """Etiketli 999 görüntünün tablosu: dosya, piksel_mm, hc_mm, grup."""
    d = pd.read_csv(Path(veri_dizini) / "training_set_pixel_size_and_HC.csv")
    d = d.iloc[:, :3]
    d.columns = ["dosya", "piksel_mm", "hc_mm"]
    # 010_HC.png ve 010_2HC.png aynı incelemeye aittir; aynı gruba konur.
    d["grup"] = [re.match(r"\d+", f).group() for f in d["dosya"]]
    return d


def bol(tablo: pd.DataFrame, tohum=42, n_test=300, n_dogrulama=100) -> pd.DataFrame:
    """Sunumdaki 699/300 ayrımı; 699'un 100'ü en iyi epoku seçmek için ayrılır.

    Aynı incelemenin görüntüleri farklı kümelere dağılmaz (veri sızıntısını önler).
    """
    rng = np.random.default_rng(tohum)
    boyutlar = tablo.groupby("grup").size()
    kume_of, kalan = {}, {"test": n_test, "dogrulama": n_dogrulama}
    for grup in rng.permutation(boyutlar.index.to_numpy()):
        n = boyutlar[grup]
        kume = next((k for k, bos in kalan.items() if n <= bos), "egitim")
        if kume != "egitim":
            kalan[kume] -= n
        kume_of[grup] = kume
    return tablo.assign(kume=tablo["grup"].map(kume_of))


def goruntu_oku(yol) -> np.ndarray:
    g = cv2.imread(str(yol), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {yol}")
    return g


def referans_oku(veri_dizini, dosya):
    """Uzman anotasyonunu (ince elips) elipse ve içi dolu maskeye çevirir."""
    a = goruntu_oku(Path(veri_dizini) / "training_set" / dosya.replace(".png", "_Annotation.png"))
    elips = anotasyondan_elips(a)
    return elips, elips.ciz(a.shape)


def on_isle(goruntu: np.ndarray) -> np.ndarray:
    """Yeniden boyutlandır, [0, 1] aralığına getir."""
    return cv2.resize(goruntu, BOYUT, interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def artir(g, m, rng):
    """Geometrik artırma + sunumdaki üç zorluğun taklidi (operatör, benek, gölge)."""
    w, h = BOYUT
    if rng.random() < 0.5:
        g, m = g[:, ::-1], m[:, ::-1]
    # Operatör farklılığı: açı, ölçek, konum ve kazanç değişimi
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-25, 25), rng.uniform(0.85, 1.2))
    M[:, 2] += rng.uniform(-0.06, 0.06, 2) * (w, h)
    g = cv2.warpAffine(np.ascontiguousarray(g), M, (w, h))
    m = cv2.warpAffine(np.ascontiguousarray(m), M, (w, h))
    g = np.clip(g, 0, 1) ** rng.uniform(0.7, 1.4) * rng.uniform(0.8, 1.2)
    # Benek gürültüsü: çarpımsal
    if rng.random() < 0.5:
        g = g * (1 + rng.normal(0, rng.uniform(0.05, 0.2), g.shape))
    # Gölge artefaktı: aşağı doğru uzanan koyu bant
    if rng.random() < 0.3:
        x, gen, ust = rng.uniform(0, w), rng.uniform(8, 35), rng.uniform(0, h * 0.6)
        yy, xx = np.mgrid[:h, :w]
        golge = np.exp(-(((xx - x) / gen) ** 2)) * (yy > ust)
        g = g * (1 - rng.uniform(0.3, 0.8) * golge)
    return np.clip(g, 0, 1).astype(np.float32), (m > 0.5).astype(np.float32)


class HC18(Dataset):
    def __init__(self, veri_dizini, tablo, artirma=False):
        self.artirma = artirma
        self.ornekler = []  # küçültülmüş hâlleri belleğe sığar (~800 MB)
        for dosya in tablo["dosya"]:
            g = on_isle(goruntu_oku(Path(veri_dizini) / "training_set" / dosya))
            _, m = referans_oku(veri_dizini, dosya)
            m = cv2.resize(m.astype(np.float32), BOYUT, interpolation=cv2.INTER_AREA)
            self.ornekler.append((g, (m > 0.5).astype(np.float32)))

    def __len__(self):
        return len(self.ornekler)

    def __getitem__(self, i):
        g, m = self.ornekler[i]
        if self.artirma:
            g, m = artir(g, m, np.random.default_rng(int(torch.randint(2 ** 31, (1,)))))
        return torch.from_numpy(g[None].copy()), torch.from_numpy(m[None].copy())
