"""Yeni görüntülerde HC ölçümü.

Tek görüntü:       python olc.py goruntu.png --piksel-mm 0.12 --cizim sonuc.png
Resmî test kümesi: python olc.py data/test_set --piksel-csv data/test_set_pixel_size.csv --csv sonuclar/resmi_test_tahminleri.csv

CSV çıktısı HC18 yarışmasının gönderim biçimindedir (elips parametreleri, mm).
"""
import argparse
from pathlib import Path

import cv2
import pandas as pd

from hc18.olcum import hc_mm
from hc18.tahmin import model_yukle, tahmin_et
from hc18.veri import goruntu_oku


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("girdi", type=Path, help="görüntü dosyası veya klasör")
    olcek = p.add_mutually_exclusive_group(required=True)
    olcek.add_argument("--piksel-mm", type=float, help="tek görüntünün piksel boyutu (mm)")
    olcek.add_argument("--piksel-csv", type=Path, help="dosya adı, piksel boyutu tablosu")
    p.add_argument("--model", default="sonuclar/unet.pt")
    p.add_argument("--csv", type=Path)
    p.add_argument("--cizim", type=Path, help="tek görüntü için elips çizimi")
    a = p.parse_args()
    if a.girdi.is_dir() != bool(a.piksel_csv):
        p.error("klasör için --piksel-csv, tek görüntü için --piksel-mm verin")

    if a.piksel_csv:
        t = pd.read_csv(a.piksel_csv)
        isler = [(a.girdi / f, mm) for f, mm in zip(t.iloc[:, 0], t.iloc[:, 1])]
    else:
        isler = [(a.girdi, a.piksel_mm)]

    model, satirlar = model_yukle(a.model), []
    for yol, mm in isler:
        g = goruntu_oku(yol)
        _, e = tahmin_et(model, g)
        if e is None:
            print(f"{yol.name}: baş bulunamadı")
            satirlar.append({"filename": yol.name})
            continue
        print(f"{yol.name}: HC = {hc_mm(e, mm):.1f} mm")
        satirlar.append({"filename": yol.name, "center_x_mm": e.cx * mm, "center_y_mm": e.cy * mm,
                         "semi_axes_a_mm": e.a * mm, "semi_axes_b_mm": e.b * mm, "angle_rad": e.aci})
        if a.cizim and len(isler) == 1:
            renkli = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            renkli[e.ciz(g.shape, 2) > 0] = (0, 255, 0)
            cv2.imwrite(str(a.cizim), renkli)
    if a.csv:
        pd.DataFrame(satirlar).to_csv(a.csv, index=False)


if __name__ == "__main__":
    main()
