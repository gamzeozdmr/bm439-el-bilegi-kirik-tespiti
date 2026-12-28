# Çocuk El Bileği Röntgenlerinde YOLO26 ile Kırık ve Eşlik Eden Bulguların Tespiti

Bilgisayar Görmesi dersi dönem projesi. Çocuk el bileği röntgenlerinde 6 bulguyu (kırık, periost reaksiyonu, metal, pronator işareti, yumuşak doku bulgusu, kemik anomalisi) kutu içine alarak bulan bir nesne tespit modeli. Ana karşılaştırma YOLOv8s (temel) ve YOLO26s, üzerine iki iyileştirme: CLAHE ön işlemesi ve sınıf dengeli örnekleme.

> Bu bir ders projesidir. Eğitim amaçlıdır, tıbbi tanı yerine geçmez.

## Veri
- Ad: GRAZPEDWRI-DX. Nagy ve ark., Scientific Data 9, 222 (2022), https://doi.org/10.1038/s41597-022-01328-z
- Lisans: CC BY 4.0. 20.327 görüntü, 6.091 hasta, Graz Tıp Üniversitesi.
- Bu projede Kaggle'daki kopya kullanıldı (jasonroggy/grazpedwri-dx). Orijinal kaynak yukarıdaki makaledir.
- Kullanılan 6 sınıf: fracture, periostealreaction, metal, pronatorsign, softtissue, boneanomaly.
- Resmî eğitim/doğrulama/test ayrımı yok. Hasta bazlı, sınıflara göre dengelenmiş %70/15/15 ayrım yaptık (seed 42): eğitim 14.195, doğrulama 2.990, test 3.142 görüntü. Aynı hastanın görüntüleri tek kümede kalır. Ayrım listesi `veri_manifesti/ayrim.csv` içinde (her görüntünün hasta numarası ve kümesi). Hiçbir hasta iki kümede yer almaz.
- Ön işleme: yüzde 0,5-99,5 aralığını 8 bite çekme, en uzun kenar 640, JPEG kalitesi 95. İsteğe bağlı CLAHE (clip 2.0, 8x8).

## Klasörler
| Klasör | İçerik |
|---|---|
| `src/` | `01_veri_hazirlik.ipynb` (ayrım ve ön işleme), `02_egitim.ipynb` (eğitim), `03_degerlendirme.ipynb` (test, hata analizi), `04_ornekler_karsilastirma.ipynb` (aynı test görüntülerinde D1/D2/D4 karşılaştırma şekilleri), `05_nmssiz_ve_bozulma.ipynb` (NMS'siz mod ve görüntü bozulması testi), `06_rapor_sekilleri.ipynb` (rapordaki veri örnekleri, karşılaştırma ve eğitim eğrisi şekilleri), `aciklanabilirlik_eigencam.py` (ısı haritaları), `predict.py` (komut satırı çıkarım) |
| `configs/` | Her deney için Ultralytics ayarları (`*_args.yaml`) ve veri yapılandırması (`*_data.yaml`). Bunlar Kaggle koşusunun kaydıdır, içindeki `/kaggle/...` yolları o koşuya aittir; 02 notebook'u bu dosyaları kendi ortamında yeniden üretir |
| `environment/` | `requirements.txt`, `ortam_bilgisi.txt` (işletim sistemi, GPU, sürümler) |
| `experiments/` | Her deney için JSON kaydı, `results.csv` ve eğitim grafikleri. `deney_kayit_tablosu.csv` hepsini tek tabloda toplar |
| `results/` | Test metrikleri, ablation, boyut ve alçı analizi, hata örnekleri ve gerekçeleri, karışıklık matrisi |
| `results/rapor_sekilleri/` | Rapora giren son şekiller (06 notebook çıktıları, karışıklık matrisi ve mimari şema) |
| `weights/` | Her deneyin en iyi ağırlığı (`D1_best.pt` ... `D4_s43_best.pt`, her biri yaklaşık 20 MB) |
| `results/05/` | 05 notebook çıktıları: NMS'li ve NMS'siz karşılaştırma, hız, bozulma testi sonuçları ve şekilleri |
| `ornekler/` | Küçük çıkarım denemesi için 8 gerçek test röntgeni (3 başarılı, 5 hatalı örnek; `results/ornekler_listesi.csv`) |
| `demo/` | Gradio web arayüzü (röntgen yükle, bulguları gör) |
| `report/` | Rapor (PDF ve düzenlenebilir DOCX) |
| `veri_manifesti/` | Ayrım listesi (ayrim.csv, kutular.csv, tekrar.csv) |

## Deneyler
Hepsinde: ön eğitimli (COCO) başlangıç ağırlığı, görüntü boyutu 640, batch 16, AdamW, lr0 0.001, 50 epoch, deterministik mod.

| Kod | Model | Ön işleme | Dengeli örnekleme | Seed |
|---|---|---|---|---|
| D1 | YOLOv8s | düz | hayır | 42 |
| D2 | YOLO26s | düz | hayır | 42, 43 |
| D3 | YOLO26s | CLAHE | evet | 42 |
| D4 | YOLO26s | düz | evet | 42, 43 |
| D5 | YOLO26s | CLAHE | hayır | 42 |

Dengeli örnekleme: sadece eğitim kümesinde, LVIS'teki "repeat factor sampling" mantığıyla (eşik t = 0.1) nadir sınıflı görüntüler daha çok tekrarlanır. Bu yüzden D3 ve D4'ün eğitim listesi 15.460 görüntüdür (diğerleri 14.195). Aynı 50 epoch'ta daha fazla adım atılmış olur.

Sonuçların tamamı `experiments/deney_kayit_tablosu.csv` ve `results/` içindedir. Eşik ve en iyi epoch sadece doğrulama setinde seçildi, test seti sadece raporlama için kullanıldı.

## Çalıştırma (Kaggle)
Eğitim ve değerlendirme Kaggle notebook'larında yapıldı (Python 3.13, Tesla T4 x2).
1. `src/01_veri_hazirlik.ipynb`: GRAZPEDWRI-DX veri setini Add Input ile ekle, çalıştır. Çıktı: ayrım listesi ve ön işlenmiş görüntüler.
2. `src/02_egitim.ipynb`: 01'in çıktısını Add Input ile ekle. Ayar hücresinde `DENEY` (D1...D5) ve `SEED` seç (`EPOCHS` 50 olarak kayıtlı), GPU aç, çalıştır. Aynı ayarla seed 43 için `SEED = 43` yazın.
3. `src/03_degerlendirme.ipynb`: 01 çıktısını, orijinal veri setini ve eğitim çıktılarını ekle, GPU aç, çalıştır. Çıktılar `sonuclar/` klasörüne yazılır.
4. `src/04_ornekler_karsilastirma.ipynb`: 01 çıktısı, orijinal veri seti ve `02_egitim_D1`, `02_egitim_D2`, `02_egitim_D4` çıktılarını ekle (GPU gerekmez). Karşılaştırma şekillerini ve `ornekler/` klasörünü üretir.
5. `src/05_nmssiz_ve_bozulma.ipynb`: 01 çıktısı, `02_egitim_D2` ve `02_egitim_D4` çıktılarını ekle, GPU aç. NMS'li ve NMS'siz modu, ayrıca bozulmuş test görüntülerinde başarıyı ölçer (`sonuclar05/`).
6. `src/06_rapor_sekilleri.ipynb`: 01 çıktısı ile `02_egitim_D1`, `02_egitim_D2` ve `02_egitim_D4` çıktılarını ekle (GPU gerekmez, internet açık). Rapor şekillerini `rapor_sekilleri/` klasörüne yazar.
7. Isı haritaları (CPU yeter): `python src/aciklanabilirlik_eigencam.py weights/D4_best.pt ornekler results/aciklanabilirlik_eigencam.png`

Notebook'lar `/kaggle/input` altındaki dosyaları otomatik bulur, elle yol yazmak gerekmez. Temiz oturumda baştan sona çalışacak şekilde hazırlandı.

## Küçük örnekte çıkarım
```
pip install -r environment/requirements.txt
python src/predict.py --weights weights/D4_best.pt --source ornekler/ --out cikti/ --conf 0.27
```
`ornekler/` klasörüne png/jpg röntgen koyun (16 bit PNG'ler de olur). D3 ve D5 ağırlıkları için `--clahe` ekleyin. D4'ün eşiği doğrulama setinde 0.273 seçildi.

## Demo arayüzü
```
cd demo
pip install -r requirements.txt
python app.py
```
Tarayıcıda yazdırılan adresi açın, röntgen dosyası yükleyin. Demo D4 ağırlığını kullanır (`demo/weights/best.pt`).

## Dış kaynaklar ve katkı
- Ultralytics 8.4.231 (YOLO eğitim/değerlendirme kütüphanesi; tohum 43 koşturmaları 8.4.233 ile yapıldı), COCO ile ön eğitilmiş yolov8s.pt ve yolo26s.pt ağırlıkları.
- Bu projenin kod ve metin hazırlığında Claude (Anthropic) yapay zekâ asistanı kullanıldı. Deneylerin çalıştırılması, sonuçların kontrolü ve yorumu proje sahibine aittir.
- Ayrıntılı kaynakça rapordadır.
## Gösterim videosu
Demo kaydı (bir başarılı, bir başarısız örnek): https://drive.google.com/drive/folders/1lk8UPdAB7WxvebdJKja80F0XGImsYhxu?usp=sharing 
