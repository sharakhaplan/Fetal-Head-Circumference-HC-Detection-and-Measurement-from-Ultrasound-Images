# Ultrason Görüntülerinden Fetal Baş Çevresinin (HC) Otomatik Ölçülmesi

HC18 veri setiyle eğitilmiş bir U-Net, fetal başı ultrasonda bulur. Maskeye elips
oturtulur ve elipsin çevresi piksel boyutuyla milimetreye çevrilir.

> Araştırma ve eğitim amaçlıdır. Tanı koymaz, hastalık sınıflandırmaz.

## Sonuçlar (eğitimde kullanılmayan 300 görüntü)

| Segmentasyon | Ortalama | | HC ölçümü | Değer |
|---|---|---|---|---|
| Dice / F1 | 0,967 | | MAE | 2,27 mm |
| IoU | 0,938 | | RMSE | 3,84 mm |
| Piksel doğruluğu | 0,984 | | Ortalama fark (model − uzman) | +0,08 mm |
| | | | %95 uyum sınırları | −7,5 ile +7,6 mm |

![Uzman ve model ölçümlerinin karşılaştırması](sonuclar/uyum.png)
![En iyi, ortanca ve en kötü örnekler](sonuclar/ornekler.png)

**Güçlü yön:** Ortanca mutlak hata 1,5 mm; ortalama fark sıfıra çok yakın.

**Zayıf yön:** 300 görüntünün 6'sında hata 10 mm'yi aşıyor. En kötü örnekte (`009_HC.png`)
model gövdenin bir kısmını da başa katmış ve 62,3 mm yerine 100,4 mm ölçmüş. Ortalama Dice
küçük başlarda en düşük (0,947; orta 0,979, büyük 0,975), mm cinsinden hata ise büyük
başlarda en yüksek (2,9 mm).

**Random Forest karşılaştırması:** Sunumdaki şemada HC, piksel boyutu ve sınırdaki piksel
sayısından Random Forest ile tahmin ediliyor. Aynı U-Net çıktısıyla bu yolun MAE'si 4,47 mm,
elips yönteminin 2,27 mm. Bu yüzden ana yöntem elips.

## Çalıştırma

```bash
pip install -r requirements.txt
```

Eğitilmiş model `sonuclar/unet.pt` içinde; tek görüntü ölçmek için veri seti gerekmez:

```bash
python olc.py goruntu.png --piksel-mm 0.12 --cizim sonuc.png
```

Eğitim ve değerlendirme için HC18'i <https://zenodo.org/records/1327317> adresinden indirip
`data/` altına açın (`data/training_set/`, `data/test_set/` ve iki CSV dosyası). Sonra:

```bash
python egit.py --epok 40
python degerlendir.py
python -m pytest
```

`egit.py`, `sonuclar/` içindeki hazır modelin üzerine yazar; korumak için `--cikti baska_klasor` verin.

## Yöntem

- **Bölme:** Etiketli 999 görüntü 699/300 ayrıldı. 699'un 100'ü en iyi epoku seçmek için
  doğrulamaya ayrıldı, model 599 görüntüyle eğitildi. Aynı numaralı görüntüler (`010_HC`,
  `010_2HC`) aynı kümede tutuldu.
- **Etiket:** Uzmanın çizdiği elips çizgisi içi dolu maskeye çevrildi.
- **Model:** 4 seviyeli U-Net, 16 başlangıç filtresi, 384×256 girdi, BCE + Dice kaybı.
- **Artırma:** Çevirme, döndürme, ölçekleme, parlaklık; ayrıca yapay benek gürültüsü ve gölge.
- **Ölçüm:** Maskenin dış sınırına elips oturtulur (OpenCV), çevre Ramanujan formülüyle bulunur.
  Uzman anotasyonlarına uygulandığında CSV'deki HC'den ortalama 0,009 mm sapar.

## Sınırlar

- Resmî 335 test görüntüsünün cevapları yayımlanmadığı için sonuçlar etiketli veriden ayrılan
  300 görüntüye aittir. `sonuclar/resmi_test_tahminleri.csv` yalnızca tahmin içerir, puanlanmadı.
- Dosyalarda hasta kimliği yok. Aynı kişinin farklı numaralı incelemeleri ayrı kümelere
  düşmüş olabilir; bu, sonuçları olduğundan iyi gösterebilir.
- Tek merkez verisidir; başka cihaz ve kliniklere genellenebilirliği göstermez.

## Dosyalar

| Dosya | Görev |
|---|---|
| `hc18/veri.py` | veri okuma, bölme, artırma |
| `hc18/model.py` | U-Net ve kayıp |
| `hc18/olcum.py` | maske → elips → mm |
| `hc18/tahmin.py` | modeli yükleme, tek görüntü tahmini |
| `hc18/metrikler.py` | Dice, IoU, doğruluk, MAE, RMSE |
| `egit.py`, `degerlendir.py`, `olc.py` | eğitim, test, yeni görüntü ölçümü |
| `sonuclar/` | model, metrikler, tahminler, grafikler |

## Kaynaklar

- van den Heuvel ve ark. (2018), *PLoS ONE*, doi:10.1371/journal.pone.0200412. HC18 veri seti, CC BY 4.0.
- Ronneberger ve ark. (2015), U-Net, doi:10.1007/978-3-319-24574-4_28
