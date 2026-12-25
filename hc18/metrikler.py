"""Sunumdaki başarım ölçütleri: Dice/F1, IoU, piksel doğruluğu, MAE, RMSE, uyum."""
import numpy as np


def segmentasyon(tahmin: np.ndarray, referans: np.ndarray) -> dict:
    t, r = tahmin > 0, referans > 0
    kesisim, birlesim = (t & r).sum(), (t | r).sum()
    toplam = t.sum() + r.sum()
    return {
        "dice": float(2 * kesisim / toplam) if toplam else 1.0,
        "iou": float(kesisim / birlesim) if birlesim else 1.0,
        "dogruluk": float((t == r).mean()),
    }


def hc_olcum(tahmin, referans) -> dict:
    """HC hataları (mm). Ölçülemeyen görüntüler ayrıca sayılır, sessizce atılmaz."""
    tahmin, referans = np.asarray(tahmin, float), np.asarray(referans, float)
    gecerli = np.isfinite(tahmin)
    fark = (tahmin - referans)[gecerli]
    sapma, ss = fark.mean(), fark.std(ddof=1)
    return {
        "n": int(gecerli.sum()),
        "olculemeyen": int((~gecerli).sum()),
        "mae_mm": float(np.abs(fark).mean()),
        "rmse_mm": float(np.sqrt((fark ** 2).mean())),
        "medyan_mutlak_hata_mm": float(np.median(np.abs(fark))),
        "maks_mutlak_hata_mm": float(np.abs(fark).max()),
        "mape_yuzde": float((np.abs(fark) / referans[gecerli]).mean() * 100),
        "ortalama_sapma_mm": float(sapma),
        "uyum_siniri_alt_mm": float(sapma - 1.96 * ss),
        "uyum_siniri_ust_mm": float(sapma + 1.96 * ss),
    }
