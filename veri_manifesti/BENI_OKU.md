# Veri ayrım manifesti

Veri setinin kendisi (20.327 röntgen) lisans/boyut nedeniyle pakete konmadı. Kaynak ve lisans README'de yazıyor (CC BY 4.0).
Bu klasördeki dosyalar ayrımı ve etiketleri birebir yeniden üretmeye yeter:

- `ayrim.csv`  : her görüntü için `filestem, patient_id, ayrim` (train / val / test). 20.327 satır, 6.091 hasta; hiçbir hasta birden fazla kümede değil.
- `kutular.csv`: orijinal etiketlerdeki tüm kutular (9 sınıf). Sütunlar: görüntü, sınıf, x, y, w, h (normalize), orijinal genişlik/yükseklik, 640 pikseldeki kutu boyutu, hasta no. Eğitimde bunlardan 6 sınıf kullanıldı.
- `tekrar.csv` : dengeli örnekleme için her eğitim görüntüsünün tekrar sayısı (toplam 15.460).

Ayrım kuralı: her hastaya görüntülerinde bulunan en nadir sınıf etiket verilir; hastalar bu etikete göre katmanlı (stratified) olarak %70/15/15 bölünür (seed 42).
