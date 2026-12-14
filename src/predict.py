"""Komut satırından çıkarım: bir röntgen dosyasını (ya da klasörü) okuyup bulguları çizer ve yazdırır.

Örnek:
    python src/predict.py --weights weights/D4_best.pt --source ornekler/ --out cikti/ --conf 0.27
Eğitimdeki ön işlemin aynısı uygulanır (yüzde 0,5-99,5 aralığı 8 bite, en uzun kenar 640, JPEG q95).
CLAHE sadece D3 ve D5 ağırlıkları için gerekir: --clahe
Bu bir ders projesidir, tıbbi tanı yerine geçmez.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

SINIFLAR = ["fracture", "periostealreaction", "metal", "pronatorsign", "softtissue", "boneanomaly"]


def hazirla(yol, clahe=False, hedef=640):
    a = cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_UNCHANGED)          # 16 bit PNG'ler doğru okunur; np.fromfile Windows'ta Türkçe karakterli yollar için gerekli
    if a is None:
        raise ValueError(f"Okunamadı: {yol}")
    if a.ndim == 3:
        a = cv2.cvtColor(a[:, :, :3], cv2.COLOR_BGR2GRAY)
    a = a.astype(np.float32)
    alt, ust = np.percentile(a, (0.5, 99.5))
    a = (np.clip((a - alt) / (ust - alt + 1e-6), 0, 1) * 255).astype(np.uint8)
    olcek = hedef / max(a.shape)
    a = cv2.resize(a, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
    if clahe:
        a = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(a)
    _, kodlu = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return cv2.imdecode(kodlu, cv2.IMREAD_GRAYSCALE)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--source", required=True, help="görüntü dosyası ya da klasör (png/jpg)")
    p.add_argument("--out", default="cikti")
    p.add_argument("--conf", type=float, default=0.27, help="güven eşiği (D4 için doğrulamada seçilen: 0.273)")
    p.add_argument("--clahe", action="store_true")
    a = p.parse_args()

    model = YOLO(a.weights)
    kaynak = Path(a.source)
    dosyalar = sorted(f for f in ([kaynak] if kaynak.is_file() else kaynak.iterdir()) if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for f in dosyalar:
        gri = hazirla(f, a.clahe)
        sonuc = model.predict(cv2.cvtColor(gri, cv2.COLOR_GRAY2BGR), imgsz=640, conf=a.conf, verbose=False)[0]
        kutular = sonuc.boxes
        print(f"{f.name}: {len(kutular)} bulgu")
        for b in kutular:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0]]
            ad = SINIFLAR[int(b.cls)]
            print(f"   {ad:20s} güven={float(b.conf):.2f}  kutu=({x1},{y1},{x2},{y2})")
        cv2.imencode(".jpg", sonuc.plot())[1].tofile(str(Path(a.out) / f"{f.stem}_tahmin.jpg"))


if __name__ == "__main__":
    main()
