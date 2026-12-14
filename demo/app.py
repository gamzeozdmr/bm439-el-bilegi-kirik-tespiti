"""Çocuk el bileği röntgenlerinde kırık ve eşlik eden bulguların tespiti - demo arayüzü.

Çalıştırma:  python app.py   (sonra tarayıcıda yazdırılan adresi aç)
Bu bir ders projesidir, tıbbi tanı yerine geçmez.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import gradio as gr
from ultralytics import YOLO

# ------------------------------------------------------------------ AYARLAR
KLASOR = Path(__file__).parent
MODEL_YOLU = KLASOR / "weights" / "best.pt"   # seçilen modelin ağırlığı
CLAHE_KULLAN = False       # D4 CLAHE olmadan (düz) veriyle eğitildi
VARSAYILAN_ESIK = 0.27     # D4 için doğrulama setinde seçilen eşik (0.273)
HEDEF = 640                # eğitimdeki görüntü boyutu (en uzun kenar)
CLAHE_LIMIT, CLAHE_KARE = 2.0, 8

SINIFLAR = ["fracture", "periostealreaction", "metal", "pronatorsign", "softtissue", "boneanomaly"]
TURKCE = {
    "fracture": "Kırık",
    "periostealreaction": "Periost reaksiyonu",
    "metal": "Metal (implant/tel)",
    "pronatorsign": "Pronator işareti",
    "softtissue": "Yumuşak doku bulgusu",
    "boneanomaly": "Kemik anomalisi",
}
RENKLER = {"fracture": (230, 40, 40), "periostealreaction": (255, 140, 0), "metal": (30, 144, 255),
           "pronatorsign": (50, 205, 50), "softtissue": (186, 85, 211), "boneanomaly": (0, 190, 190)}
UYARI = "⚠️ **Bu bir ders projesidir, eğitim amaçlıdır. Tıbbi tanı yerine geçmez; gerçek bir değerlendirme için doktora başvurun.**"

model = YOLO(str(MODEL_YOLU))


def yazi_tipi(boyut):
    adaylar = []
    try:
        from matplotlib import font_manager
        adaylar.append(font_manager.findfont("DejaVu Sans"))
    except Exception:
        pass
    adaylar += ["DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"]
    for a in adaylar:
        try:
            return ImageFont.truetype(a, boyut)       # Türkçe karakterleri (ş, ğ, ı) çizebilen yazı tipi
        except Exception:
            continue
    return ImageFont.load_default()


def rontgen_hazirla(yol, islenmis=False):
    """Eğitimdeki ön işlemin aynısı: yüzde 0,5-99,5 aralığını 8 bite çek, 640 piksele küçült, (CLAHE), JPEG q95.
    islenmis=True ise görüntü zaten eğitim klasöründen geliyordur, tekrar işlenmez."""
    a = cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_UNCHANGED)      # 16 bit PNG'ler doğru okunur; np.fromfile Windows'ta Türkçe karakterli yollar için gerekli
    if a is None:
        raise ValueError("Dosya görüntü olarak okunamadı.")
    if a.ndim == 3:
        a = cv2.cvtColor(a[:, :, :3], cv2.COLOR_BGR2GRAY)
    if islenmis:
        return a
    a = a.astype(np.float32)
    alt, ust = np.percentile(a, (0.5, 99.5))
    a = np.clip((a - alt) / (ust - alt + 1e-6), 0, 1)
    a = (a * 255).astype(np.uint8)
    olcek = HEDEF / max(a.shape)
    a = cv2.resize(a, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
    if CLAHE_KULLAN:
        a = cv2.createCLAHE(clipLimit=CLAHE_LIMIT, tileGridSize=(CLAHE_KARE, CLAHE_KARE)).apply(a)
    _, kodlu = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return cv2.imdecode(kodlu, cv2.IMREAD_GRAYSCALE)


def guven_etiketi(g):
    if g >= 0.60:
        return "yüksek"
    if g >= 0.40:
        return "orta"
    return "düşük"


def hex_renk(ad):
    r, g, b = RENKLER[ad]
    return f"#{r:02x}{g:02x}{b:02x}"


LEJANT = "".join(f'<span class="lej"><i style="background:{hex_renk(a)}"></i>{TURKCE[a]}</span>' for a in SINIFLAR)
BOS = '<div class="bos">Görüntü seçilmedi.</div>'


def sonuc_html(esik, bulgular):
    """bulgular: (sınıf adı, güven, (x1, y1, x2, y2)) listesi, güvene göre sıralı."""
    e = f"%{float(esik) * 100:.0f}"
    if not bulgular:
        return (f'<div class="ozet">Eşik ({e}) üzerinde bulgu işaretlenmedi.</div>'
                '<p class="not">Bu, bulgu olmadığı anlamına gelmez. Eşiği düşürerek tekrar deneyebilirsiniz.</p>')
    sayac = {}
    for ad, _, _ in bulgular:
        sayac[ad] = sayac.get(ad, 0) + 1
    ozet = ", ".join(f"{TURKCE[a]}: {n}" for a, n in sayac.items())
    satir = "".join(
        f'<tr><td><i class="kare" style="background:{hex_renk(ad)}"></i>{TURKCE[ad]}</td><td class="sag">%{g * 100:.0f}</td>'
        f'<td>{guven_etiketi(g)}</td><td class="kutu">{x1:.0f}, {y1:.0f} - {x2:.0f}, {y2:.0f}</td></tr>'
        for ad, g, (x1, y1, x2, y2) in bulgular)
    return (f'<div class="ozet">{len(bulgular)} bulgu işaretlendi (eşik {e}). {ozet}.</div>'
            f'<table class="bulgu"><thead><tr><th>Bulgu</th><th class="sag">Güven</th><th>Düzey</th><th>Kutu (piksel)</th></tr></thead>'
            f'<tbody>{satir}</tbody></table>'
            '<p class="not">Güven değeri modelin kendi çıktısıdır, doğru olma olasılığı değildir. '
            'Düşük güvenli işaretler yanlış alarm olabilir. Kutu koordinatları 640 piksele küçültülmüş görüntüye göredir.</p>')


def analiz(yol, esik, islenmis=False):
    if yol is None:
        return None, BOS
    try:
        gri = rontgen_hazirla(yol, islenmis)
    except Exception as hata:
        return None, f'<div class="bos">Görüntü okunamadı: {hata}</div>'
    bgr = cv2.cvtColor(gri, cv2.COLOR_GRAY2BGR)
    r = model.predict(bgr, conf=float(esik), iou=0.7, imgsz=HEDEF, verbose=False)[0]

    resim = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cizim = ImageDraw.Draw(resim)
    font = yazi_tipi(max(13, resim.width // 46))
    bulgular = []
    for kutu, c, g in sorted(zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
                                 r.boxes.conf.cpu().numpy()), key=lambda t: -t[2]):
        ad = SINIFLAR[c]
        renk = RENKLER[ad]
        x1, y1, x2, y2 = [float(v) for v in kutu]
        cizim.rectangle([x1, y1, x2, y2], outline=renk, width=2)
        etiket = f"{TURKCE[ad]} %{g * 100:.0f}"
        kutu_yazi = cizim.textbbox((x1, y1), etiket, font=font)
        yazi_g, yazi_h = kutu_yazi[2] - kutu_yazi[0] + 6, kutu_yazi[3] - kutu_yazi[1] + 4
        yazi_x = min(max(x1, 0), resim.width - yazi_g)            # etiket görüntü dışına taşmasın
        yazi_y = max(y1 - yazi_h, 0)
        cizim.rectangle([yazi_x, yazi_y, yazi_x + yazi_g, yazi_y + yazi_h], fill=renk)
        cizim.text((yazi_x + 3, yazi_y), etiket, fill=(255, 255, 255), font=font)
        bulgular.append((ad, float(g), (x1, y1, x2, y2)))
    return resim, sonuc_html(esik, bulgular)


# ------------------------------------------------------------------ ÖRNEKLER
ORNEK_AD = [("basarili_1", "Örnek 1 - başarılı"), ("basarili_2", "Örnek 2 - başarılı"), ("basarili_3", "Örnek 3 - başarılı"),
            ("hata_alcili_metal", "Örnek 4 - alçı ve metal, kırık kaçıyor"), ("hata_kacirilan_kirik", "Örnek 5 - kaçırılan kırık"),
            ("hata_kucuk_kirik", "Örnek 6 - küçük kırık kaçıyor"), ("hata_yanlis_alarm_dusuk_guven", "Örnek 7 - düşük güvenli yanlış alarm"),
            ("hata_yanlis_alarm_konum", "Örnek 8 - kutu konumu hatalı")]
ORNEK_YOLLARI = sorted(str(p) for p in (KLASOR / "examples").glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
ORNEK_SECENEK = [(next((t for k, t in ORNEK_AD if Path(p).stem.startswith(k)), Path(p).stem), i) for i, p in enumerate(ORNEK_YOLLARI)]

def logo_html():
    """Üniversite logosu: bu klasöre 'logo.png' (ya da logo.jpg / logo.svg) koyulursa başlık çubuğunda gösterilir.
    Dosya yoksa başlık logosuz çalışır, hata vermez."""
    import base64
    tipler = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".svg": "image/svg+xml", ".webp": "image/webp"}
    for uzanti, tip in tipler.items():
        yol = KLASOR / f"logo{uzanti}"
        if yol.exists():
            veri = base64.b64encode(yol.read_bytes()).decode()
            return f'<img class="logo" src="data:{tip};base64,{veri}" alt="Düzce Üniversitesi logosu">'
    return ""


LOGO = logo_html()

CSS = """
.logo {height: 38px; width: auto; background: #fff; padding: 3px 5px; border-radius: 2px; margin-right: 12px; display: block;}
.cubuk .sol {display: flex; align-items: center;}
.gradio-container {max-width: 1280px !important; margin: 0 auto !important; font-family: "Segoe UI", system-ui, Arial, sans-serif !important;}
body, .gradio-container {background: #f3f3f3 !important;}
footer {display: none !important;}
.cubuk {background: #2b2f33; color: #e9e9e9; padding: 10px 16px; font-size: 15px; display: flex; justify-content: space-between; align-items: center;}
.cubuk b {font-weight: 600; color: #ffffff !important;}
.cubuk span {font-size: 12.5px; color: #b5b9bd;}
.baslik {font-size: 13px; font-weight: 600; color: #333; border-bottom: 1px solid #c9c9c9; padding-bottom: 4px; margin: 2px 0 8px 0;}
.viewer img {background: #111;}
.viewer, .viewer > div {background: #111 !important; border-radius: 0 !important;}
.ozet {font-size: 14px; color: #222; margin: 6px 0;}
.bos {color: #777; font-size: 13.5px; padding: 8px 0;}
table.bulgu {width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 4px; border: 0 !important; outline: 0 !important;}
table.bulgu, table.bulgu * {border-left: 0 !important; border-right: 0 !important;}
.bulgu th {text-align: left; font-weight: 600; color: #555; border-bottom: 1px solid #bbb !important; padding: 3px 6px 3px 0;}
.bulgu td {padding: 4px 6px 4px 0; border-bottom: 1px solid #e3e3e3 !important; color: #222;}
.bulgu tr, .bulgu thead, .bulgu tbody {border: none !important; background: transparent !important;}
.bulgu th, .bulgu td {border-left: none !important; border-right: none !important; border-top: none !important; background: transparent !important;}
.bulgu .sag {text-align: right; padding-right: 14px;}
.bulgu .kutu {color: #666; font-size: 12px; white-space: nowrap;}
.kare {display: inline-block; width: 10px; height: 10px; margin-right: 7px;}
.not {font-size: 12px; color: #666; margin: 8px 0 0 0; line-height: 1.5;}
.lej {display: inline-block; font-size: 12.5px; color: #333; margin-right: 16px;}
.lej i {display: inline-block; width: 10px; height: 10px; margin-right: 5px;}
button.primary {background: #2f5d8a !important; border: 1px solid #2f5d8a !important; color: #fff !important; font-weight: 500 !important;}
button.primary:hover {background: #264b70 !important;}
"""

TEMA = gr.themes.Base(primary_hue="blue", neutral_hue="gray", radius_size=gr.themes.sizes.radius_sm,
                      font=["Segoe UI", "system-ui", "Arial", "sans-serif"])

with gr.Blocks(title="El bileği röntgeni bulgu tespiti", analytics_enabled=False) as demo:
    gr.HTML(f'<div class="cubuk"><div class="sol">{LOGO}<b>Çocuk el bileği röntgeni - kırık ve eşlik eden bulguların tespiti</b></div>'
            '<span>BM439 Bilgisayar Görmesi dönem projesi. Ders projesidir, tıbbi tanı için kullanılmaz.</span></div>')
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=340):
            gr.HTML('<div class="baslik">Görüntü</div>')
            girdi = gr.File(type="filepath", file_types=[".png", ".jpg", ".jpeg"], label="Röntgen dosyası (PNG, JPG)", height=110)   # gr.Image 16 bit PNG'yi bozduğu için gr.File kullanılır
            if ORNEK_SECENEK:
                ornek = gr.Dropdown(choices=ORNEK_SECENEK, value=None, label="Ya da örnek görüntü seç", interactive=True)
            esik = gr.Slider(0.05, 0.90, value=VARSAYILAN_ESIK, step=0.01, label="Güven eşiği",
                             info="Düşük eşik daha çok bulgu ve daha çok yanlış alarm verir. Önerilen: 0,27")
            islenmis = gr.Checkbox(value=False, label="Görüntü zaten ön işlenmiş (640 piksellik jpg)")
            dugme = gr.Button("Analiz et", variant="primary")
            gr.HTML('<div class="baslik" style="margin-top:14px">Sonuç</div>')
            metin = gr.HTML(BOS)
        with gr.Column(scale=7):
            gr.HTML('<div class="baslik">Model çıktısı</div>')
            cikti = gr.Image(show_label=False, type="pil", height=600, interactive=False, elem_classes="viewer")
            gr.HTML(f'<div style="margin-top:6px">{LEJANT}</div>')

    def ornek_sec(i, esik_, islenmis_):
        if i is None:
            return None, None, BOS
        yol = ORNEK_YOLLARI[int(i)]
        resim, html = analiz(yol, esik_, islenmis_)
        return yol, resim, html

    dugme.click(analiz, inputs=[girdi, esik, islenmis], outputs=[cikti, metin])
    girdi.upload(analiz, inputs=[girdi, esik, islenmis], outputs=[cikti, metin])
    esik.release(analiz, inputs=[girdi, esik, islenmis], outputs=[cikti, metin])
    if ORNEK_SECENEK:
        ornek.change(ornek_sec, inputs=[ornek, esik, islenmis], outputs=[girdi, cikti, metin])

if __name__ == "__main__":
    demo.launch(theme=TEMA, css=CSS)
