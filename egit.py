"""U-Net eğitimi.  Örnek: python egit.py --veri data --epok 40"""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from hc18.model import UNet, bce_dice_kaybi
from hc18.veri import HC18, bol, tablo_oku


@torch.no_grad()
def dogrula(model, yukleyici, cihaz):
    model.eval()
    dice = []
    for x, y in yukleyici:
        t, y = model(x.to(cihaz)) > 0, y.to(cihaz) > 0
        dice += (2 * (t & y).sum((1, 2, 3)) / (t.sum((1, 2, 3)) + y.sum((1, 2, 3)))).tolist()
    return float(np.mean(dice))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--veri", default="data")
    p.add_argument("--cikti", default="sonuclar")
    p.add_argument("--epok", type=int, default=40)
    p.add_argument("--yigin", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--taban", type=int, default=16, help="ilk katmandaki filtre sayısı")
    p.add_argument("--tohum", type=int, default=42)
    a = p.parse_args()

    torch.manual_seed(a.tohum)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    cikti = Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)

    tablo = bol(tablo_oku(a.veri), a.tohum)
    tablo.to_csv(cikti / "bolme.csv", index=False)
    print(tablo["kume"].value_counts().to_dict(), "cihaz:", cihaz, flush=True)
    egitim = HC18(a.veri, tablo[tablo.kume == "egitim"], artirma=True)
    dogrulama = HC18(a.veri, tablo[tablo.kume == "dogrulama"])
    yuk_e = DataLoader(egitim, a.yigin, shuffle=True, drop_last=True)
    yuk_d = DataLoader(dogrulama, a.yigin)

    # channels_last + bf16: aynı eğitim, belirgin biçimde hızlı (bf16 desteği yoksa kapalı)
    model = UNet(a.taban).to(cihaz, memory_format=torch.channels_last)
    bf16 = torch.cuda.is_bf16_supported() if cihaz == "cuda" else torch.backends.cpu.get_cpu_capability() == "AVX512"
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    takvim = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epok * len(yuk_e))

    en_iyi = 0.0
    with open(cikti / "egitim_gunlugu.csv", "w", newline="") as f:
        yaz = csv.writer(f)
        yaz.writerow(["epok", "egitim_kaybi", "dogrulama_dice"])
        for epok in range(1, a.epok + 1):
            t0, kayiplar = time.time(), []
            model.train()
            for x, y in yuk_e:
                x = x.to(cihaz, memory_format=torch.channels_last)
                with torch.autocast(cihaz, torch.bfloat16, enabled=bf16):
                    logit = model(x)
                kayip = bce_dice_kaybi(logit.float(), y.to(cihaz))
                opt.zero_grad()
                kayip.backward()
                opt.step()
                takvim.step()
                kayiplar.append(kayip.item())
            dice = dogrula(model, yuk_d, cihaz)
            yaz.writerow([epok, f"{np.mean(kayiplar):.5f}", f"{dice:.5f}"])
            f.flush()
            if dice > en_iyi:
                en_iyi = dice
                torch.save({"agirlik": model.state_dict(), "taban": a.taban, "epok": epok}, cikti / "unet.pt")
            print(f"epok {epok:3d}  kayıp {np.mean(kayiplar):.4f}  doğrulama Dice {dice:.4f}  "
                  f"({time.time() - t0:.0f} sn)", flush=True)
    print(f"En iyi doğrulama Dice: {en_iyi:.4f}")


if __name__ == "__main__":
    main()
