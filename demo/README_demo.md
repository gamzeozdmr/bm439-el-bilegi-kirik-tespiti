# Demo arayüzü (web uygulaması)

Bir röntgen görüntüsü yüklenir, model kırık ve eşlik eden bulguları kutu içine alıp Türkçe olarak gösterir.
Eşiğin üzerinde bulgu yoksa "bulgu işaretlenmedi" yazar ve eşiği düşürmeyi önerir. Ekranda her zaman "tıbbi tanı yerine geçmez" uyarısı vardır.

## Kurulum ve çalıştırma
1. Python 3.10 veya üzeri kurulu olmalı.
2. Bu klasörde terminal aç ve şunu çalıştır:
   `pip install -r requirements.txt`
3. Seçilen modelin (D4) `best.pt` dosyası `weights/` klasöründe hazır. Başka model denemek için bu dosyayı değiştir.
4. `app.py` dosyasının başındaki iki ayarı kontrol et:
   - `CLAHE_KULLAN`: D3 ve D5 için `True`, D1, D2, D4 için `False`
   - `VARSAYILAN_ESIK`: değerlendirme notebook'unun val setinde seçtiği eşik
5. `python app.py` yaz. Terminalde yazan adresi (genelde http://127.0.0.1:7860) tarayıcıda aç.

## Notlar
- Görüntü eğitimdekiyle aynı şekilde işlenir (yüzde 0,5-99,5 aralığı 8 bite çekilir, en uzun kenar 640 piksel olur, gerekirse CLAHE uygulanır).
- Orijinal 16 bit PNG röntgenler de yüklenebilir.
- Hazır `data_plain` / `data_clahe` klasöründeki 640 piksellik jpg'leri yüklerken "zaten ön işlenmiş" kutusunu işaretle.
