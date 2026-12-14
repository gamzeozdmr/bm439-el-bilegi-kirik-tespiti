"""Çocuk el bileği röntgenlerinde kırık ve eşlik eden bulguların tespiti - demo arayüzü.

Çalıştırma:  python app.py   (sonra tarayıcıda yazdırılan adresi aç)
Bu bir ders projesidir, tıbbi tanı yerine geçmez.
"""
import base64
import traceback
from html import escape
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
    islenmis=True ise ve görüntü zaten 8 bitlikse tekrar işlenmez. 16 bitlik dosya, kutu işaretli olsa bile normal ön işlemden geçer."""
    a = cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_UNCHANGED)      # 16 bit PNG'ler doğru okunur; np.fromfile Windows'ta Türkçe karakterli yollar için gerekli
    if a is None:
        raise ValueError("Dosya görüntü olarak okunamadı.")
    if a.ndim == 3:
        a = cv2.cvtColor(a[:, :, :3], cv2.COLOR_BGR2GRAY)
    if islenmis and a.dtype == np.uint8:
        return a            # zaten 8 bitlik, ön işlenmiş görüntü (ör. eğitim klasöründeki jpg): tekrar işlenmez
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


KISA_AD = {"fracture": "Kırık", "periostealreaction": "Periost reaksiyonu", "metal": "Metal", "pronatorsign": "Pronator işareti",
           "softtissue": "Yumuşak doku", "boneanomaly": "Kemik anomalisi"}      # açıklama şeridi için kısa adlar
LEJANT = "".join(f'<span class="lej"><i style="background:{hex_renk(a)}"></i>{KISA_AD[a]}</span>' for a in SINIFLAR)

TIK = 30     # sayaç kartlarındaki çizgi sayısı


def kucuk_resim(gri, kutu, boyut=96):
    """Bulgunun bulunduğu bölgeyi, listede göstermek için küçük bir kare olarak keser (data URI döner)."""
    x1, y1, x2, y2 = kutu
    h, w = gri.shape[:2]
    yarim = max(x2 - x1, y2 - y1, 32) * 0.75                      # kutunun en uzun kenarının 1,5 katı kadar çevre
    sol = min(max((x1 + x2) / 2 - yarim, 0), max(w - 2 * yarim, 0))
    ust = min(max((y1 + y2) / 2 - yarim, 0), max(h - 2 * yarim, 0))
    kes = gri[int(ust):int(ust + 2 * yarim), int(sol):int(sol + 2 * yarim)]
    if kes.size == 0:
        return ""
    olcek = boyut / max(kes.shape)
    kes = cv2.resize(kes, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
    tamam, kodlu = cv2.imencode(".jpg", kes, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(kodlu.tobytes()).decode() if tamam else ""


# --- sayaç kartları -------------------------------------------------------
SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{}</svg>'
IKON_BULGU = SVG.format('<path d="M3 8V6a2 2 0 0 1 2-2h2M17 4h2a2 2 0 0 1 2 2v2M21 16v2a2 2 0 0 1-2 2h-2M7 20H5a2 2 0 0 1-2-2v-2"/><path d="M8 12h8"/>')
IKON_KIRIK = SVG.format('<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/>')
IKON_GUVEN = SVG.format('<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>')
KIRIK_YAZI = "#ff6b6b"      # kırık renginin koyu zeminde okunur tonu (kutu rengiyle aynı ailede)


def tik_cubugu(dolu=0.0, renk="#ececec", isaret=None, karisim=None):
    """Kartın altındaki çizgi sayacı. dolu: 0-1 arası doluluk. isaret: 0-1 arası değerde daha uzun bir çizgi (eşik).
    karisim: her çizgi için ayrı renk listesi (sınıf dağılımı için)."""
    dolu_sayisi = round(min(max(dolu, 0), 1) * TIK)
    isaret_yeri = None if isaret is None else min(TIK - 1, int(min(max(isaret, 0), 1) * TIK))
    parca = []
    for i in range(TIK):
        sinif, stil = [], f"--i:{i}"
        if karisim is not None:
            sinif.append("dolu"); stil += f";background:{karisim[i]}"
        elif i < dolu_sayisi:
            sinif.append("dolu"); stil += f";background:{renk}"
        if i == isaret_yeri:
            sinif.append("isaret")
        parca.append(f'<i class="{" ".join(sinif)}" style="{stil}"></i>')
    return '<div class="tikler">' + "".join(parca) + "</div>"


def karisim_renkleri(sayac):
    """Bulguların sınıf dağılımını TIK adet çizgiye böler (her sınıfa en az bir çizgi)."""
    toplam = sum(sayac.values())
    paylar = {a: max(1, int(n / toplam * TIK)) for a, n in sayac.items()}
    en_buyuk = max(sayac, key=sayac.get)
    paylar[en_buyuk] += TIK - sum(paylar.values())
    renkler = []
    for a in sorted(sayac, key=lambda x: -sayac[x]):
        renkler += [hex_renk(a)] * paylar[a]
    return renkler


def kart(ikon, ad, deger, not_, tikler):
    return (f'<div class="kart"><div class="kart-ust"><span class="ikon">{ikon}</span><span class="kart-ad">{ad}</span></div>'
            f'<div class="kart-sayi"><b>{deger}</b><span>{not_}</span></div>{tikler}</div>')


def kartlar_html(esik, bulgular=None):
    """bulgular: None ise henüz analiz yapılmamış; boş liste ise analiz yapılmış ama eşik üstünde bulgu yok."""
    e = float(esik)
    es = f"eşik %{e * 100:.0f}"
    if bulgular is None:
        kartlar = [kart(IKON_BULGU, "Bulgu sayısı", "–", "", tik_cubugu()),
                   kart(IKON_KIRIK, "Kırık", "–", "", tik_cubugu()),
                   kart(IKON_GUVEN, "En yüksek güven", "–", es, tik_cubugu(isaret=e))]
    else:
        sayac = {}
        for b in bulgular:
            sayac[b[0]] = sayac.get(b[0], 0) + 1
        kirik = [b[1] for b in bulgular if b[0] == "fracture"]
        if bulgular:
            ust_ad, ust_g = bulgular[0][0], bulgular[0][1]                    # liste güvene göre sıralı
            k1 = kart(IKON_BULGU, "Bulgu sayısı", len(bulgular), f"{len(sayac)} sınıf", tik_cubugu(karisim=karisim_renkleri(sayac)))
            k3 = kart(IKON_GUVEN, "En yüksek güven", f"%{ust_g * 100:.0f}", es, tik_cubugu(ust_g, hex_renk(ust_ad), e))
        else:
            k1 = kart(IKON_BULGU, "Bulgu sayısı", 0, "", tik_cubugu())
            k3 = kart(IKON_GUVEN, "En yüksek güven", "–", es, tik_cubugu(isaret=e))
        if kirik:
            k2 = kart(IKON_KIRIK, "Kırık", len(kirik), f'<em style="color:{KIRIK_YAZI}">en yüksek %{max(kirik) * 100:.0f}</em>',
                      tik_cubugu(max(kirik), hex_renk("fracture")))
        else:
            k2 = kart(IKON_KIRIK, "Kırık", 0, "işaretlenmedi", tik_cubugu())
        kartlar = [k1, k2, k3]
    return '<div class="kartlar">' + "".join(kartlar) + "</div>"


# --- bulgu listesi ---------------------------------------------------------
ETIKET = {"yüksek": "Yüksek", "orta": "Orta", "düşük": "Düşük"}
HAP = {"yüksek": "yuksek", "orta": "orta", "düşük": "dusuk"}


def liste_ust(sag=""):
    return f'<div class="liste-ust"><b>Bulgular</b><span>{sag}</span></div>'


def liste_html(esik, bulgular=None):
    """bulgular: (sınıf adı, güven, (x1, y1, x2, y2), küçük resim) listesi, güvene göre sıralı."""
    e = f"%{float(esik) * 100:.0f}"
    if bulgular is None:
        return liste_ust("henüz analiz yok") + '<p class="bos">Bir röntgen yükleyin ya da hazır bir örnek seçin. Bulgular burada listelenecek.</p>'
    if not bulgular:
        return (liste_ust(f"eşik {e}") + f'<p class="bos">Eşiğin ({e}) üzerinde bulgu işaretlenmedi.</p>'
                '<p class="not">Bu, bulgu olmadığı anlamına gelmez. Eşiği düşürüp yeniden deneyin.</p>')
    satirlar = "".join(
        f'<li class="satir">'
        f'<img class="kes" src="{kes}" alt="" style="border-color:{hex_renk(ad)}">'
        f'<div class="kimlik"><b>{TURKCE[ad]}</b><span>x {x1:.0f}–{x2:.0f}, y {y1:.0f}–{y2:.0f}</span></div>'
        f'<div class="oran">%{g * 100:.0f}</div>'
        f'<span class="hap {HAP[guven_etiketi(g)]}">{ETIKET[guven_etiketi(g)]}</span>'
        f'</li>'
        for ad, g, (x1, y1, x2, y2), kes in bulgular)
    return (liste_ust(f"{len(bulgular)} bulgu, eşik {e}")
            + '<div class="sutunlar"><span>Bulgu</span><span>Güven</span><span>Düzey</span></div>'
            + f'<ul class="satirlar">{satirlar}</ul>'
            + '<p class="not">Güven değeri modelin kendi çıktısıdır, doğru olma olasılığı değildir. '
              'Düşük güvenli işaretler yanlış alarm olabilir. Koordinatlar 640 piksele küçültülmüş görüntüye göredir.</p>')


LISTE_BOS = liste_html(VARSAYILAN_ESIK)


def analiz(yol, esik, islenmis=False):
    if yol is None:
        return None, kartlar_html(esik), liste_html(esik)
    try:
        return _analiz_et(yol, esik, islenmis)
    except Exception as hata:
        traceback.print_exc()                  # ayrıntı konsolda kalır
        return None, kartlar_html(esik), liste_ust() + f'<p class="bos">Analiz sırasında bir hata oluştu: {escape(str(hata))}</p>'


def _analiz_et(yol, esik, islenmis):
    gri = rontgen_hazirla(yol, islenmis)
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
        bulgular.append((ad, float(g), (x1, y1, x2, y2), kucuk_resim(gri, (x1, y1, x2, y2))))
    return resim, kartlar_html(esik, bulgular), liste_html(esik, bulgular)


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

UST = f"""<div class="ust">
  <div class="marka">{LOGO}<div><b>Kırık tespiti</b><span>Çocuk el bileği röntgeni</span></div></div>
  <div class="bilgi-hap"><span>YOLO26s</span><span>GRAZPEDWRI-DX</span><span>6 bulgu sınıfı</span></div>
  <div class="sag-hap"><span>BM439 dönem projesi</span><span class="uyari-hap"><i></i>Tıbbi tanı değildir</span></div>
</div>"""

HERO = ('<div class="hero"><h1>El bileği röntgeninde<br>kırık tespiti</h1>'
        '<p>Röntgeni yükleyin ya da hazır bir örnek seçin. Model bulguları kutuyla işaretler ve her birinin güven değerini gösterir.</p></div>')

UYARI_SERIDI = ('<div class="uyari"><b>Ders projesi.</b> Bu araç eğitim amaçlıdır ve tıbbi tanı yerine geçmez. '
                'Gerçek bir değerlendirme için doktora başvurun.</div>')

CSS = """
:root {
  --sayfa: #0d0d0d;
  --cerceve: #171717;
  --panel: #202020;
  --girdi: #2b2b2b;
  --cizgi: #303030;
  --yazi: #f3f3f3;
  --soluk: #a1a1a1;
  --sonuk: #6f6f6f;
}

/* Gri zemin, yuvarlak paneller. Canlı renk yalnızca bulgulardan gelir:
   kutular, küçük resim çerçeveleri ve sayaç çizgileri. */

body, gradio-app, .gradio-container {
  background: var(--sayfa) !important;
  color: var(--yazi) !important;
}
.gradio-container .html-container, .gradio-container .prose, .gradio-container .prose * { color: var(--yazi); }
.gradio-container { max-width: 1400px !important; margin: 0 auto !important; padding: 24px 20px !important; }
.gradio-container * { font-variant-numeric: tabular-nums; }
footer { display: none !important; }

/* --- dis cerceve ve paneller --- */
.cerceve {
  background: var(--cerceve) !important; border: 1px solid var(--cizgi) !important;
  border-radius: 38px !important; padding: 22px 24px 24px !important; gap: 18px !important;
  box-shadow: 0 30px 80px rgba(0, 0, 0, .5);
}
.govde { gap: 22px !important; }
.sol, .sag { gap: 18px !important; }
.panel {
  background: var(--panel) !important; border: none !important; border-radius: 26px !important;
  padding: 20px 22px 22px !important; gap: 12px !important;
}

/* --- ust serit --- */
.ust { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
.marka { display: flex; align-items: center; gap: 12px; }
.marka .logo { height: 42px; width: auto; background: #fff; border-radius: 13px; padding: 4px 6px; }
.marka b { display: block; font-size: 17px; font-weight: 600; letter-spacing: -0.01em; line-height: 1.2; }
.marka span { display: block; font-size: 13px; color: var(--soluk); line-height: 1.3; }
.bilgi-hap, .sag-hap { display: flex; gap: 8px; flex-wrap: wrap; }
.bilgi-hap { margin-left: 30px; }
.sag-hap { margin-left: auto; }
.bilgi-hap span, .sag-hap span {
  display: inline-flex; align-items: center; gap: 8px; height: 40px; padding: 0 18px;
  border-radius: 999px; background: var(--girdi); font-size: 13.5px; color: #d4d4d4;
}
.uyari-hap i { width: 7px; height: 7px; border-radius: 50%; background: #f5b94a; }

/* --- baslik --- */
.gradio-container .hero h1 {
  font-size: 46px; line-height: 1.06; font-weight: 700; letter-spacing: -0.035em;
  margin: 22px 0 12px 0; color: #fff; border: none; padding: 0;
}
.gradio-container .hero p { font-size: 15px; color: var(--soluk); max-width: 540px; line-height: 1.6; margin: 0 0 6px 0; }

.panel-ust, .liste-ust { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }
.panel-ust b, .liste-ust b { font-size: 20px; font-weight: 600; letter-spacing: -0.01em; color: var(--yazi); }
.panel-ust span, .liste-ust span { font-size: 12.5px; color: var(--soluk); }

/* --- gradio bilesenlerinin ic yuzu --- */
.gradio-container .block, .gradio-container .form, .gradio-container .wrap, .gradio-container .html-container {
  background: transparent !important; border: none !important; box-shadow: none !important;
}
.gradio-container .panel .block, .gradio-container .html-container { padding: 0 !important; }
.gradio-container label span, .gradio-container [data-testid="block-info"] {
  color: var(--soluk) !important; font-size: 12.5px !important; font-weight: 500 !important;
}
.gradio-container input, .gradio-container select, .gradio-container textarea,
.gradio-container .dropdown, .gradio-container .options, .gradio-container .file-preview {
  background: var(--girdi) !important; color: var(--yazi) !important; border: none !important; border-radius: 16px !important;
}
.gradio-container .wrap-inner, .gradio-container .secondary-wrap { background: var(--girdi) !important; border: none !important; border-radius: 16px !important; }
.gradio-container .wrap-inner input { background: transparent !important; }
.gradio-container .upload-container, .gradio-container .file-preview-holder {
  background: transparent !important; border: 1px dashed #444 !important; border-radius: 20px !important;
}
.gradio-container .block:has(> .upload-container), .gradio-container .block:has(.upload-container) { background: transparent !important; }
.gradio-container [data-testid="file"], .gradio-container button.center, .gradio-container button.wide {
  background: var(--girdi) !important; border-radius: 20px !important; color: var(--soluk) !important;
}
/* yukleme alanindaki hazir ingilizce metin yerine kendi metnimiz */
[data-testid="upload-text"] { font-size: 0 !important; color: transparent !important; }
[data-testid="upload-text"] .or { display: none !important; }
[data-testid="upload-text"] .icon-wrap { width: 22px !important; height: 22px !important; color: var(--soluk) !important; }
[data-testid="upload-text"]::after {
  content: "Dosyayı buraya sürükleyin ya da seçmek için tıklayın";
  display: block; margin-top: 8px; font-size: 12.5px !important; color: var(--soluk); line-height: 1.4;
}
.gradio-container .icon-wrap svg, .gradio-container .wrap-inner svg { color: var(--soluk) !important; }
.gradio-container input[type="range"] { accent-color: #f3f3f3; }
.gradio-container input[type="number"] { border-radius: 12px !important; }
.gradio-container input[type="checkbox"] { accent-color: #f3f3f3; }

button.primary {
  background: #f3f3f3 !important; color: #111 !important; border: none !important;
  font-weight: 600 !important; font-size: 14.5px !important; border-radius: 999px !important; min-height: 48px;
}
button.primary:hover { background: #fff !important; }

/* --- goruntu alani --- */
.viewer, .viewer > div, .viewer img { background: #000 !important; }
.viewer { border-radius: 20px !important; overflow: hidden; }
.lejant { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 4px; }
.lej {
  display: inline-flex; align-items: center; gap: 7px; font-size: 12px; color: #c9c9c9;
  padding: 6px 12px 6px 10px; border-radius: 999px; background: var(--girdi);
}
.lej i { width: 8px; height: 8px; border-radius: 50%; }

/* --- sayac kartlari --- */
.kartlar { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
.kart { background: var(--panel); border-radius: 26px; padding: 17px 16px 16px; }
.kart-ust { display: flex; align-items: center; gap: 10px; }
.kart .ikon {
  flex: none; display: grid; place-items: center; width: 38px; height: 38px; border-radius: 50%;
  background: var(--girdi); color: #cfcfcf;
}
.kart .ikon svg { width: 17px; height: 17px; }
.kart-ad { font-size: 13.5px; line-height: 1.25; color: #dcdcdc; }
.kart-sayi { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 6px 8px; margin-top: 18px; min-height: 38px; }
.kart-sayi b { font-size: 32px; font-weight: 500; letter-spacing: -0.02em; line-height: 1; }
.kart-sayi span { font-size: 12.5px; color: var(--soluk); white-space: nowrap; }
.kart-sayi em { font-style: normal; }
.tikler { display: flex; align-items: flex-end; justify-content: space-between; height: 22px; margin-top: 14px; }
.tikler i { display: block; flex: none; width: 3px; height: 13px; border-radius: 2px; background: #3b3b3b; }
.tikler i.isaret { height: 22px; background: #fff !important; }
.tikler i.dolu { animation: tikle .45s ease-out both; animation-delay: calc(var(--i) * 14ms); }
@keyframes tikle { from { opacity: .15; transform: scaleY(.4); } to { opacity: 1; transform: none; } }

/* --- bulgu listesi --- */
.bos { color: var(--soluk); font-size: 13.5px; line-height: 1.6; margin: 8px 0 4px 0; }
.sutunlar, .satir { display: grid; grid-template-columns: 52px minmax(0, 1fr) 54px 76px; column-gap: 14px; align-items: center; }
.sutunlar { padding: 6px 0 4px 0; font-size: 12.5px; color: var(--soluk); }
.sutunlar span:first-child { grid-column: 1 / 3; }
ul.satirlar {
  list-style: none; margin: 0; padding: 0 4px 0 0; max-height: 440px; overflow-y: auto;
  scrollbar-width: thin; scrollbar-color: #3d3d3d transparent;
}
li.satir { padding: 6px 0; }
.kes { width: 52px; height: 52px; border-radius: 14px; object-fit: cover; border: 2px solid; background: #000; display: block; }
.kimlik b { display: block; font-size: 14.5px; font-weight: 600; line-height: 1.3; }
.kimlik span { display: block; font-size: 12px; color: var(--soluk); margin-top: 3px; }
.satir .oran { font-size: 16px; font-weight: 600; }
.hap { display: inline-flex; justify-content: center; align-items: center; height: 32px; border-radius: 999px; font-size: 12.5px; font-weight: 500; }
.hap.yuksek { color: #4ade80; background: rgba(74, 222, 128, .13); }
.hap.orta   { color: #f5b94a; background: rgba(245, 185, 74, .13); }
.hap.dusuk  { color: #8fa8ff; background: rgba(143, 168, 255, .15); }
.not { font-size: 11.5px; color: var(--sonuk); line-height: 1.65; margin: 12px 0 0 0; }

/* --- alt serit --- */
.uyari { padding: 13px 20px; border-radius: 20px; background: var(--panel); font-size: 12.5px; color: var(--soluk); line-height: 1.55; }
.uyari b { color: var(--yazi); font-weight: 600; }

@media (max-width: 560px) { .kartlar { grid-template-columns: 1fr; } }
@media (prefers-reduced-motion: reduce) { .tikler i.dolu { animation: none; } }
@media (max-width: 860px) {
  .gradio-container { padding: 12px 10px !important; }
  .cerceve { border-radius: 26px !important; padding: 16px !important; }
  .gradio-container .hero h1 { font-size: 32px; }
  .bilgi-hap, .sag-hap { margin-left: 0; }
}
"""

TEMA = gr.themes.Base(
    primary_hue="neutral", neutral_hue="neutral",
    radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("DM Sans"), "Segoe UI", "system-ui", "sans-serif"],
)

with gr.Blocks(title="El bileği röntgeni bulgu tespiti", analytics_enabled=False) as demo:
    with gr.Column(elem_classes="cerceve"):
        gr.HTML(UST)
        with gr.Row(equal_height=False, elem_classes="govde"):
            with gr.Column(scale=7, min_width=380, elem_classes="sol"):
                gr.HTML(HERO)
                with gr.Column(elem_classes="panel"):
                    gr.HTML('<div class="panel-ust"><b>Model çıktısı</b><span>eşiğin üzerindeki kutular</span></div>')
                    cikti = gr.Image(show_label=False, type="pil", height=560, interactive=False, elem_classes="viewer",
                                     buttons=["download", "fullscreen"], placeholder="Analiz sonucu burada görünecek")
                    gr.HTML(f'<div class="lejant">{LEJANT}</div>')
            with gr.Column(scale=5, min_width=380, elem_classes="sag"):
                with gr.Column(elem_classes="panel"):
                    gr.HTML('<div class="panel-ust"><b>Röntgen</b><span>PNG ya da JPG</span></div>')
                    with gr.Row(equal_height=False):
                        girdi = gr.File(type="filepath", file_types=[".png", ".jpg", ".jpeg"], label="Röntgen dosyası", height=112, min_width=150)   # gr.Image 16 bit PNG'yi bozduğu için gr.File kullanılır
                        with gr.Column(min_width=150, elem_classes="alan"):
                            if ORNEK_SECENEK:
                                ornek = gr.Dropdown(choices=ORNEK_SECENEK, value=None, label="Hazır örnek", interactive=True)
                            islenmis = gr.Checkbox(value=False, label="Görüntü zaten ön işlenmiş (640 piksellik jpg)")
                    esik = gr.Slider(0.05, 0.90, value=VARSAYILAN_ESIK, step=0.01, label="Güven eşiği",
                                     info="Düşürmek yanlış alarmı artırır. Önerilen: 0,27")
                    dugme = gr.Button("Analiz et", variant="primary")
                kartlar = gr.HTML(kartlar_html(VARSAYILAN_ESIK))
                with gr.Column(elem_classes="panel"):
                    liste = gr.HTML(LISTE_BOS)
        gr.HTML(UYARI_SERIDI)

    def ornek_sec(i, esik_, islenmis_):
        if i is None:
            return None, None, kartlar_html(esik_), liste_html(esik_)
        yol = ORNEK_YOLLARI[int(i)]
        resim, k, l = analiz(yol, esik_, islenmis_)
        return yol, resim, k, l

    cikislar = [cikti, kartlar, liste]
    dugme.click(analiz, inputs=[girdi, esik, islenmis], outputs=cikislar)
    girdi.upload(analiz, inputs=[girdi, esik, islenmis], outputs=cikislar)
    esik.release(analiz, inputs=[girdi, esik, islenmis], outputs=cikislar)
    if ORNEK_SECENEK:
        ornek.change(ornek_sec, inputs=[ornek, esik, islenmis], outputs=[girdi] + cikislar)

if __name__ == "__main__":
    # koyu mod sinifi: gradio'nun kendi bilesenleri (dosya kutusu, secenek listesi, etiketler) da koyu cizilir
    demo.launch(theme=TEMA, css=CSS, js="() => { document.body.classList.add('dark'); }")
