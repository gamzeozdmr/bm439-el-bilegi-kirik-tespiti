"""EigenCAM (gradyansız): D4 boyun çıkışlarındaki özellik haritasının ilk ana bileşeni.
Kullanım: python src/aciklanabilirlik_eigencam.py weights/D4_best.pt ornekler results/aciklanabilirlik_eigencam.png
"""
import sys, re
from pathlib import Path
import numpy as np, cv2, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

AGIRLIK = sys.argv[1]; ORNEK = Path(sys.argv[2]); CIKTI = Path(sys.argv[3])
SINIFLAR = ["fracture","periostealreaction","metal","pronatorsign","softtissue","boneanomaly"]
RENK = {0:(230,40,40),1:(255,140,0),2:(30,144,255),3:(50,205,50),4:(186,85,211),5:(0,190,190)}
ESIK = 0.273

yolo = YOLO(AGIRLIK); net = yolo.model.float().eval()
kafa = net.model[-1]
print("Detect girişleri (katman no):", kafa.f)
etkin = {}
def kanca(i):
    def f(m, g, c): etkin[i] = c.detach()
    return f
for i in kafa.f: net.model[i].register_forward_hook(kanca(i))

def hazirla(yol):
    a = cv2.imread(str(yol), cv2.IMREAD_UNCHANGED).astype(np.float32)
    lo, hi = np.percentile(a, (0.5, 99.5)); a = (np.clip((a-lo)/(hi-lo+1e-6),0,1)*255).astype(np.uint8)
    s = 640/max(a.shape); a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    _, k = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 95]); return cv2.imdecode(k, cv2.IMREAD_GRAYSCALE)

def eigencam(akt, h, w):
    """akt: (1,C,H,W) -> (h,w) 0-1 ısı haritası (ilk ana bileşen izdüşümü)."""
    A = akt[0].cpu().numpy(); C, H, W = A.shape
    X = A.reshape(C, -1).T; X = X - X.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    p = X @ Vt[0]
    norm = np.linalg.norm(A.reshape(C, -1), axis=0)
    if np.corrcoef(p, norm)[0, 1] < 0: p = -p          # işaret belirsizliği: aktivasyon büyüklüğüyle aynı yönlü olsun
    p = p.reshape(H, W); p = np.clip(p, 0, None)
    p = (p - p.min()) / (p.max() - p.min() + 1e-9)
    return cv2.resize(p, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)

yollar = sorted(ORNEK.glob("*.png"))
olc = ["P3 (ince, stride 8)", "P4 (orta, stride 16)", "P5 (kaba, stride 32)"]
fig, eks = plt.subplots(len(yollar), 4, figsize=(11, 4.2*len(yollar)))
for r, y in enumerate(yollar):
    g = hazirla(y); h, w = g.shape
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    x = np.pad(g, ((0, ph), (0, pw)), constant_values=114)
    t = torch.from_numpy(np.stack([x]*3)).float()[None] / 255
    etkin.clear()
    with torch.no_grad(): net(t)
    sonuc = yolo.predict(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), conf=ESIK, imgsz=640, verbose=False)[0]
    tem = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB).copy()
    for (x1,y1,x2,y2), c, cf in zip(sonuc.boxes.xyxy.cpu().numpy(), sonuc.boxes.cls.cpu().numpy().astype(int), sonuc.boxes.conf.cpu().numpy()):
        cv2.rectangle(tem, (int(x1),int(y1)), (int(x2),int(y2)), RENK[c], 2)
    ad = re.sub(r"^(basarili_\d|hata_[a-z_]+?)_(\d{4}_)", r"\1 \2", y.stem)
    eks[r,0].imshow(tem); eks[r,0].set_title(f"{ad[:34]}\nD4 tahmini ({len(sonuc.boxes)} kutu)", fontsize=8)
    for k, i in enumerate(kafa.f):
        cam = eigencam(etkin[i], h + ph, w + pw)[:h, :w]
        isi = cv2.applyColorMap((cam*255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
        kar = (0.55*cv2.cvtColor(g, cv2.COLOR_GRAY2RGB) + 0.45*isi).astype(np.uint8)
        eks[r,k+1].imshow(kar); eks[r,k+1].set_title(olc[k], fontsize=8)
    for a in eks[r]: a.axis("off")
plt.suptitle("EigenCAM: özellik haritasında en baskın bölgeler (sınıfa özgü değil, tanı kanıtı değil)", fontsize=10)
plt.tight_layout(rect=[0, 0, 1, 0.985]); plt.savefig(CIKTI, dpi=110); print("kaydedildi:", CIKTI)
