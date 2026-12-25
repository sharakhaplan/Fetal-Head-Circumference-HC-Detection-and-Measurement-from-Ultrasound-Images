"""Maske -> elips -> milimetre cinsinden baş çevresi (HC).

Manuel ölçümün adımlarını taklit eder: kafatası dış kenarını bul, elips yerleştir,
çevreyi piksel boyutuyla mm'ye çevir.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass
class Elips:
    cx: float      # merkez (piksel)
    cy: float
    a: float       # yarı büyük eksen (piksel)
    b: float       # yarı küçük eksen (piksel)
    aci: float     # büyük eksenin x ekseniyle açısı (radyan, [0, pi))

    def cevre(self) -> float:
        """Ramanujan yaklaşımıyla elips çevresi (piksel)."""
        h = ((self.a - self.b) / (self.a + self.b)) ** 2
        return math.pi * (self.a + self.b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))

    def ciz(self, sekil, kalinlik=-1) -> np.ndarray:
        """Elipsi 0/1 maske olarak çizer (kalinlik=-1: içi dolu)."""
        tuval = np.zeros(sekil, np.uint8)
        kutu = ((self.cx, self.cy), (2 * self.a, 2 * self.b), math.degrees(self.aci))
        cv2.ellipse(tuval, kutu, 1, kalinlik)
        return tuval


def elips_oturt(noktalar: np.ndarray) -> Elips | None:
    """(N, 2) x-y noktalarına en küçük kareler elipsi oturtur."""
    if len(noktalar) < 5:
        return None
    (cx, cy), (d1, d2), derece = cv2.fitEllipse(noktalar.reshape(-1, 1, 2).astype(np.float32))
    if not np.isfinite([cx, cy, d1, d2, derece]).all() or min(d1, d2) <= 0:
        return None
    if d1 < d2:
        d1, d2, derece = d2, d1, derece + 90
    return Elips(cx, cy, d1 / 2, d2 / 2, math.radians(derece) % math.pi)


def anotasyondan_elips(anotasyon: np.ndarray) -> Elips | None:
    """HC18 anotasyonu ince bir elips çizgisidir; çizgi piksellerine elips oturtur."""
    y, x = np.nonzero(anotasyon > 0)
    return elips_oturt(np.stack([x, y], 1))


def maskeden_elips(maske: np.ndarray) -> Elips | None:
    """Tahmin maskesinin en büyük parçasının dış sınırına elips oturtur."""
    konturlar, _ = cv2.findContours((maske > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_NONE)
    if not konturlar:
        return None
    kontur = max(konturlar, key=cv2.contourArea)[:, 0]
    # Görüntü kenarına yapışan noktalar kafatası sınırı değil, kesilme çizgisidir.
    h, w = maske.shape
    ic = (kontur[:, 0] > 0) & (kontur[:, 0] < w - 1) & (kontur[:, 1] > 0) & (kontur[:, 1] < h - 1)
    return elips_oturt(kontur[ic])


def hc_mm(elips: Elips | None, piksel_mm: float) -> float:
    """Baş çevresi (mm); elips bulunamadıysa NaN."""
    return float("nan") if elips is None else elips.cevre() * piksel_mm
