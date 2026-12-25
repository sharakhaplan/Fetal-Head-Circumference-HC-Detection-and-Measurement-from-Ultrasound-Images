"""Eğitimde hiç kullanılmayan 300 test görüntüsünde başarım ölçümü.

Örnek: python degerlendir.py --veri data
Çıktılar: metrikler.json, test_sonuclari.csv ve grafikler (sonuclar/).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from hc18.metrikler import hc_olcum, segmentasyon
from hc18.olcum import hc_mm
from hc18.tahmin import model_yukle, tahmin_et
from hc18.veri import goruntu_oku, referans_oku

MAVI, TURUNCU, METIN, SOLUK = "#257de0", "#eb6834", "#0b0b0b", "#898781"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOLUK,
                     "axes.grid": True, "grid.color": "#e1e0d9", "axes.axisbelow": True,
                     "text.color": METIN, "figure.dpi": 160, "font.size": 9})


def cizgi_pikseli(elips, sekil):
    return 0 if elips is None else int(elips.ciz(sekil, 1).sum())


def rf_karsilastirma(veri, tablo, test):
    """Sunumdaki şemadaki yol: (piksel boyutu, sınırdaki piksel sayısı) -> Random Forest -> HC."""
    eg = tablo[tablo.kume != "test"]
    x2 = []
    for dosya in eg["dosya"]:
        elips, maske = referans_oku(veri, dosya)
        x2.append(cizgi_pikseli(elips, maske.shape))
    rf = RandomForestRegressor(300, random_state=0)
    rf.fit(np.c_[eg["piksel_mm"], x2], eg["hc_mm"])
    tahmin = rf.predict(test[["piksel_mm", "sinir_pikseli"]].to_numpy())
    return np.where(test["sinir_pikseli"] > 0, tahmin, np.nan)


def grafik_uyum(d, m, yol):
    fig, (s, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    uc = [d.hc_mm.min() - 10, d.hc_mm.max() + 10]
    s.plot(uc, uc, color=SOLUK, lw=1)
    s.scatter(d.hc_mm, d.hc_tahmin_mm, s=14, color=MAVI, alpha=.6, lw=0)
    s.set(xlabel="Uzman HC (mm)", ylabel="Model HC (mm)", title="Model ve uzman ölçümü")
    b.scatter((d.hc_mm + d.hc_tahmin_mm) / 2, d.hc_tahmin_mm - d.hc_mm, s=14, color=MAVI, alpha=.6, lw=0)
    for y, ad, stil in ((m["ortalama_sapma_mm"], "ortalama fark", "-"),
                        (m["uyum_siniri_ust_mm"], "+1,96 SS", "--"), (m["uyum_siniri_alt_mm"], "−1,96 SS", "--")):
        b.axhline(y, color=METIN, lw=1, ls=stil)
        b.text(1.01, y, f"{ad}\n{y:+.1f} mm".replace(".", ","), transform=b.get_yaxis_transform(), va="center", fontsize=8)
    b.set(xlabel="İki ölçümün ortalaması (mm)", ylabel="Model − uzman (mm)", title="Bland–Altman")
    fig.tight_layout()
    fig.savefig(yol)


def grafik_ornekler(veri, model, d, yol):
    import cv2
    sirali = d.sort_values("mutlak_hata_mm", na_position="last")["dosya"].tolist()
    n = len(sirali)
    secim = [("En iyi", sirali[:2]), ("Ortanca", sirali[n // 2:n // 2 + 2]), ("En kötü", sirali[-2:][::-1])]
    fig, eks = plt.subplots(2, 3, figsize=(11, 6.6))
    for sutun, (ad, dosyalar) in enumerate(secim):
        for satir, dosya in enumerate(dosyalar):
            g = goruntu_oku(Path(veri) / "training_set" / dosya)
            _, ref = referans_oku(veri, dosya)
            _, elips = tahmin_et(model, g)
            renkli = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
            cizimler = [(ref, (235, 104, 52))]
            if elips is not None:
                cizimler.append((elips.ciz(g.shape), (57, 160, 255)))
            for maske, renk in cizimler:
                k, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(renkli, k, -1, renk, 3)
            r = d.set_index("dosya").loc[dosya]
            e = eks[satir, sutun]
            e.imshow(renkli)
            e.axis("off")
            e.set_title(f"{ad} · {dosya}\nuzman {r.hc_mm:.1f} mm, model {r.hc_tahmin_mm:.1f} mm".replace(".", ",").replace(",png", ".png"),
                        fontsize=8)
    fig.legend(handles=[plt.Line2D([], [], color=TURUNCU, label="Uzman"), plt.Line2D([], [], color="#39a0ff", label="Model")],
               loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(yol)


def grafik_egitim(gunluk, yol):
    g = pd.read_csv(gunluk)
    fig, eks = plt.subplots(1, 2, figsize=(9, 3.2))
    for e, s, ad in ((eks[0], "egitim_kaybi", "Eğitim kaybı (BCE + Dice)"), (eks[1], "dogrulama_dice", "Doğrulama Dice")):
        e.plot(g.epok, g[s], color=MAVI, lw=2)
        e.set(xlabel="Epok", title=ad)
    fig.tight_layout()
    fig.savefig(yol)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--veri", default="data")
    p.add_argument("--cikti", default="sonuclar")
    a = p.parse_args()
    cikti = Path(a.cikti)
    model = model_yukle(cikti / "unet.pt")
    tablo = pd.read_csv(cikti / "bolme.csv")
    test = tablo[tablo.kume == "test"]

    satirlar = []
    for r in test.itertuples():
        g = goruntu_oku(Path(a.veri) / "training_set" / r.dosya)
        _, ref = referans_oku(a.veri, r.dosya)
        maske, elips = tahmin_et(model, g)
        satirlar.append({"dosya": r.dosya, "piksel_mm": r.piksel_mm, "hc_mm": r.hc_mm,
                         "hc_tahmin_mm": hc_mm(elips, r.piksel_mm), "sinir_pikseli": cizgi_pikseli(elips, g.shape),
                         **segmentasyon(maske, ref)})
    d = pd.DataFrame(satirlar)
    d["hc_rf_mm"] = rf_karsilastirma(a.veri, tablo, d)
    d["mutlak_hata_mm"] = (d.hc_tahmin_mm - d.hc_mm).abs()

    # Güçlü/zayıf yönler: hatayı baş büyüklüğüne göre üç eşit gruba ayır.
    d["hc_grubu"] = pd.qcut(d.hc_mm, 3, labels=["küçük", "orta", "büyük"])
    grup = d.groupby("hc_grubu", observed=True).agg(
        n=("dosya", "size"), hc_min=("hc_mm", "min"), hc_maks=("hc_mm", "max"), dice=("dice", "mean"), mae_mm=("mutlak_hata_mm", "mean"))
    m = {
        "segmentasyon": {k: {"ortalama": d[k].mean(), "ss": d[k].std(), "en_dusuk": d[k].min()} for k in ("dice", "iou", "dogruluk")},
        "hc_elips": hc_olcum(d.hc_tahmin_mm, d.hc_mm),
        "hc_random_forest": hc_olcum(d.hc_rf_mm, d.hc_mm),
        "hc_grubuna_gore": grup.to_dict("index"),
    }
    d.round(4).to_csv(cikti / "test_sonuclari.csv", index=False)
    (cikti / "metrikler.json").write_text(json.dumps(m, indent=2, ensure_ascii=False))
    grafik_uyum(d, m["hc_elips"], cikti / "uyum.png")
    grafik_ornekler(a.veri, model, d, cikti / "ornekler.png")
    grafik_egitim(cikti / "egitim_gunlugu.csv", cikti / "egitim.png")
    print(json.dumps(m, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
