"""
YOLO teorisi: grid, anchor box, kutu çözme, NMS (NumPy ile)


Çalıştırma (proje kökünden, venv açıkken):
    python 08_yolo_teorisi/yolo_teorisi.py
Pencere açılırsa bir tuşa basınca kapanır, ESC ile atlanır. Sonuç görseli outputs/ klasörüne de kaydedilir.


YOLO NEDİR?
-----------
YOLO = "You Only Look Once" (resme sadece bir kez bakarsın). Bir resimdeki nesneleri bulan (object detection)
bir modeldir. Çıktısı: her nesne için bir KUTU (nerede?), bir SINIF (ne?) ve bir GÜVEN SKORU (ne kadar emin?).

Eski yöntemler (R-CNN ailesi) iki aşamalıydı (two-stage):
    1) resimde "nesne olabilecek" yüzlerce bölge öner
    2) her bölgeyi ayrı ayrı sınıflandır
Bu doğru ama yavaştı. YOLO ise tek aşamalıdır (one-stage): resim tek bir sinir ağından bir kez geçer,
kutular ve sınıflar aynı anda çıkar. Bu yüzden hızlıdır ve videoda gerçek zamanlı çalışabilir.


TEMEL FİKİR (6 adım, aşağıda hepsini sayılarla göstereceğiz)
-----------------------------------------------------------
    1) Resmi bir ızgaraya (grid) böl, örneğin 13x13 hücre.
    2) Her nesneyi, MERKEZİ hangi hücreye düşüyorsa o hücre tahmin eder.
    3) Her hücre kutu (x, y, genişlik, yükseklik) + objectness ("burada nesne var mı?") + sınıf olasılıkları tahmin eder.
    4) Kutuyu sıfırdan tahmin etmek zordur, o yüzden "anchor" denen şablon kutular kullanılır,
       ağ sadece "şablonu ne kadar kaydır/büyüt" der.
    5) Aynı nesne için komşu hücrelerden birden çok kutu gelir.
    6) NMS (Non-Maximum Suppression) bunların en iyisini tutup kalanları siler.


MİMARİ: üç parça
-----------------
    backbone : resimden özellik çıkaran CNN (kenar, doku, şekil...). Bir önceki CNN görevinde öğrendiğimiz şey.
    neck     : farklı çözünürlükteki özellikleri birleştirir (FPN / PAN). Küçük ve büyük nesneyi birlikte görmeyi sağlar.
    head     : son kısım; kutu ve sınıf tahminlerini üretir.


VERSİYONLAR (v1 -> v12). Özet bilgidir, kesin ayrıntı için resmi makalelere/belgelere bak.
-----------------------------------------------------------------------------------------
    v1  (2015) Fikrin kendisi: grid + tek geçiş. 7x7 grid, hücre başına 2 kutu, 20 sınıf. Küçük ve birbirine
               yakın nesnelerde zayıf (bir hücre tek sınıf tahmin eder).
    v2  (2016) ANCHOR BOX geldi (k-means ile bulunuyor), batch normalization, Darknet-19 backbone.
    v3  (2018) Darknet-53 backbone, 3 FARKLI ÖLÇEKTE tahmin (küçük nesneler için ince grid), 9 anchor,
               sınıflar için sigmoid (bir nesne birden çok etiket alabilir).
    v4  (2020) CSPDarknet53, SPP + PANet neck, Mosaic veri artırma gibi eğitim hileleri.
    v5  (2020) Ultralytics, PyTorch ile. Kolay eğitim/kullanım, n/s/m/l/x boyutları (nano ... extra large).
    v6  (2022) Meituan. Endüstriyel kullanım ve hız odaklı, yeniden parametrelenebilir backbone.
    v7  (2022) E-ELAN, model re-parametrization, eğitimde ekstra kazanım teknikleri.
    v8  (2023) Ultralytics. ANCHOR-FREE (anchor yok), decoupled head (kutu ve sınıf ayrı kafalarda).
               Tek çatıda detect / segment / pose / classify. Bizim pratikte kullanacağımız ailenin başı.
    v9  (2024) PGI + GELAN: derin ağda bilgi kaybını azaltma.
    v10 (2024) NMS'siz eğitim: çıkarımda NMS gerekmez, gecikme azalır.
    v11 (2024) Ultralytics. Daha verimli bloklar, aynı doğrulukta daha az parametre.
    v12 (2025) Attention (dikkat mekanizması) merkezli mimari.

    Büyük trendler: (1) anchor'lı -> anchor-free, (2) kutu ve sınıf için ayrı kafalar (decoupled head),
    (3) NMS bağımlılığını azaltma, (4) CNN'e attention eklenmesi.
    v5, v8, v11 gibi Ultralytics sürümleri `pip install ultralytics` ile hazır kullanılabilir.


SÖZLÜK
------
    bbox (bounding box) : nesneyi çevreleyen dikdörtgen. [x1, y1, x2, y2] (sol üst, sağ alt köşe).
    IoU                 : iki kutunun örtüşme oranı = ortak alan / birleşim alanı (0 ile 1 arası).
    objectness          : "bu kutuda herhangi bir nesne var mı?" olasılığı.
    confidence (skor)   : objectness x sınıf olasılığı. Düşük skorlu kutular atılır.
    stride              : grid hücresinin piksel boyutu (416 resim / 13 hücre = 32).
    anchor              : önceden seçilmiş şablon kutu boyutu (genişlik x yükseklik).
    NMS                 : aynı nesne için gelen çoklu kutulardan en iyisini tutma.
    mAP                 : modelin doğruluk ölçüsü (aşağıda anlatılıyor).
"""
from pathlib import Path

import cv2
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

SHOW_WINDOWS = True
IMG_SIZE = 416               # YOLOv3'ün klasik girdi boyutu: 416x416 piksel
GRID = 13                    # 13x13 hücre
STRIDE = IMG_SIZE // GRID    # bir hücre 32 piksel


def show(title, image):
    global SHOW_WINDOWS
    if not SHOW_WINDOWS:
        return
    cv2.imshow(title, image)
    if cv2.waitKey(0) == 27:
        SHOW_WINDOWS = False
    cv2.destroyWindow(title)


def box_iou(a, b):
    """İki kutunun [x1, y1, x2, y2] IoU'su."""
    # Ortak (kesişim) dikdörtgenin genişliği ve yüksekliği. Kutular hiç değmiyorsa negatif çıkar, 0'a çekiyoruz.
    inter_w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    inter_h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = inter_w * inter_h
    # Birleşim = iki alanın toplamı - ortak alan (ortak alan iki kez sayıldığı için bir kez çıkarılır)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def sigmoid(x):
    """Herhangi bir sayıyı 0 ile 1 arasına sıkıştırır. 0 -> 0.5, büyük pozitif -> 1'e yakın, büyük negatif -> 0'a yakın."""
    return 1 / (1 + np.exp(-x))


# ============================================================
# 1) GRID: nesneyi hangi hücre tahmin eder?
# ============================================================
# Resmi 13x13'lük bir ızgaraya böldük (her hücre 32x32 piksel). Kural: nesnenin MERKEZİ hangi hücreye
# düşüyorsa o hücre o nesneden sorumludur. Nesne büyük olup başka hücrelere taşsa bile sadece merkez hücre tahmin eder.
#
# Neden ızgara? Ağın çıktısı sabit boyutlu bir tablo olmalı (13x13xN). Nesne sayısı resimden resme değişir,
# ama "her hücre ya bir nesne bulur ya bulmaz" diyerek sabit boyutlu bir çıktıyla değişken sayıda nesneyi anlatabiliriz.
gt_box = (150, 100, 330, 300)  # x1, y1, x2, y2: elimizdeki "doğru cevap" (ground truth) kutusu
center_x = (gt_box[0] + gt_box[2]) / 2
center_y = (gt_box[1] + gt_box[3]) / 2
box_w = gt_box[2] - gt_box[0]
box_h = gt_box[3] - gt_box[1]

col = int(center_x // STRIDE)        # "//" tam sayı bölmesi: merkez kaçıncı sütunda?
row = int(center_y // STRIDE)        # kaçıncı satırda?
offset_x = center_x / STRIDE - col   # merkezin hücre İÇİNDEKİ konumu (0 = sol kenar, 1 = sağ kenar)
offset_y = center_y / STRIDE - row
print("--- 1) Grid ---")
print(f"nesne merkezi: ({center_x:.0f}, {center_y:.0f}), boyut: {box_w}x{box_h}")
print(f"merkez {STRIDE} piksellik hücrelere bölününce: {center_x / STRIDE:.2f}, {center_y / STRIDE:.2f}")
print(f"sorumlu hücre: satır {row}, sütun {col}, hücre içi konum ({offset_x:.2f}, {offset_y:.2f})")
# Okuma: 7.50 demek "7. sütunun tam ortası" (7 tam hücre + yarım hücre). 6.25 demek 6. satırın üstten çeyreği.
# Ağ bu hücrede merkezin hücre içindeki yerini (0.50, 0.25) olarak tahmin etmeyi öğrenir.


# ============================================================
# 2) ÇIKTI TENSÖRÜ: ağ tam olarak ne döndürüyor?
# ============================================================
# Ağın çıktısı bir sayı tablosudur (tensor). Her hücre için bir sayı listesi vardır. Listenin içeriği:
#     [x, y, w, h, objectness, sınıf_1_olasılığı, sınıf_2_olasılığı, ... sınıf_C_olasılığı]
#      ^^^^^^^^^^  ^^^^^^^^^^   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#      kutu (4)    "nesne var mı?" (1)        hangi sınıf? (C tane)
# Bir hücre birden çok kutu tahmin edebilir (v1'de 2, v3'te 3 anchor başına bir kutu).
print("\n--- 2) Çıktı tensörü ---")
v1_channels = 2 * 5 + 20   # 2 kutu x (4 kutu + 1 objectness) + 20 sınıf
print(f"YOLOv1: 7x7 grid, hücre başına 2 kutu, 20 sınıf -> 7x7x{v1_channels} = {7 * 7 * v1_channels} sayı")
v3_channels = 3 * (5 + 80)  # 3 anchor x (4 kutu + 1 objectness + 80 sınıf)
v3_total = sum(s * s * 3 for s in (13, 26, 52))
print(f"YOLOv3 (416): her ölçekte hücre başına 3 anchor x (4 kutu + 1 objectness + 80 sınıf) = {v3_channels} kanal")
print(f"  13x13x{v3_channels}, 26x26x{v3_channels}, 52x52x{v3_channels} -> toplam {v3_total} kutu tahmini")
# v3'te 3 ölçek var: 13x13 (kaba grid, büyük nesneler), 26x26 (orta), 52x52 (ince grid, küçük nesneler).
# Küçük bir nesne ince gridde daha net yakalanır. 80 = COCO veri setindeki sınıf sayısı (kişi, araba, kedi...).
v8_total = sum(s * s for s in (80, 40, 20))
print(f"YOLOv8 (640, anchor yok): 8/16/32 stride -> {v8_total} tahmin, her biri 4 kutu + 80 sınıf = (84, {v8_total})")
# v8'de ayrı bir objectness yok ve anchor yok: her grid noktası doğrudan 4 kutu sayısı + 80 sınıf puanı verir.
# 640 / 8 = 80, 640 / 16 = 40, 640 / 32 = 20 hücre. Çıktı (84, 8400): "8400 aday kutu, her biri 84 sayı".


# ============================================================
# 3) ANCHOR BOX: şablon kutular
# ============================================================
# Sorun: ağdan "sıfırdan kutunun genişliği ve yüksekliğini söyle" demek zor ve kararsız (kutular çok farklı boyutlarda).
# Çözüm (v2 ile geldi): veri setindeki tipik kutu boyutlarını önceden belirle, bunlara ANCHOR de.
# Ağ artık "kutu 156x198 piksel" demez, "şu anchor'ı şu kadar büyüt" der. Kolay bir iş.
# Anchor'lar şablon boyutlardır, konum bilgisi taşımazlar: her hücrenin merkezine yerleştirilirler.
anchors = np.array([(10, 13), (16, 30), (33, 23),
                    (30, 61), (62, 45), (59, 119),
                    (116, 90), (156, 198), (373, 326)], dtype=float)  # YOLOv3'ün COCO anchor'ları (piksel)
# Dokuz anchor üç gruba bölünür: ilk 3'ü küçük nesneler (ince grid), sonraki 3'ü orta, son 3'ü büyük nesneler (13x13 grid).


def wh_iou(wh, centers):
    """Kutuları aynı köşeye koyup sadece genişlik/yükseklik IoU'sunu hesaplar."""
    # Konumu yok sayıyoruz çünkü anchor'ın konumu yok, sadece şekil karşılaştırılıyor.
    inter = np.minimum(wh[:, None, 0], centers[None, :, 0]) * np.minimum(wh[:, None, 1], centers[None, :, 1])
    union = (wh[:, 0] * wh[:, 1])[:, None] + (centers[:, 0] * centers[:, 1])[None, :] - inter
    return inter / union


# Eğitimde nesneyi hangi anchor'a atayacağız? Şekli en çok benzeyene (IoU'su en yüksek olana).
ious = wh_iou(np.array([[box_w, box_h]], dtype=float), anchors)[0]
best = int(ious.argmax())
print("\n--- 3) Anchor seçimi ---")
for (aw, ah), iou in zip(anchors, ious):
    mark = "  <- en iyi" if iou == ious.max() else ""
    print(f"anchor {aw:>3.0f}x{ah:<3.0f} IoU = {iou:.3f}{mark}")
print(f"nesne {box_w}x{box_h}, en yakın anchor {anchors[best][0]:.0f}x{anchors[best][1]:.0f}")


# ============================================================
# 4) KUTU ÇÖZME: ağın ham çıktısı -> gerçek kutu
# ============================================================
# Ağ kutuyu doğrudan piksel olarak değil, anchor'a göre düzeltme olarak tahmin eder (tx, ty, tw, th):
#     bx = sigmoid(tx) + hücre_sütunu        by = sigmoid(ty) + hücre_satırı      (merkez, hücre biriminde)
#     bw = anchor_w * exp(tw)                bh = anchor_h * exp(th)              (boyut, piksel)
# Neden böyle?
#   - sigmoid 0-1 arası verir: merkez hücrenin İÇİNDE kalır. Ağ yanlışlıkla çok uzağa tahmin edemez, eğitim kararlı olur.
#   - exp her zaman pozitif: genişlik asla negatif çıkmaz. tw = 0 demek "anchor ile aynı boyut", tw > 0 büyüt, tw < 0 küçült.
# Aşağıda tersini yapıp (kutudan tx, ty, tw, th'ye) ağın öğrenmesi gereken değerleri buluyoruz,
# sonra bunları çözüp aynı kutuyu geri elde ediyoruz.
anchor_w, anchor_h = anchors[best]
tx = np.log(offset_x / (1 - offset_x))    # sigmoid'in tersi (logit)
ty = np.log(offset_y / (1 - offset_y))
tw = np.log(box_w / anchor_w)
th = np.log(box_h / anchor_h)
print("\n--- 4) Kutu çözme ---")
print(f"ağın öğrenmesi gereken değerler: tx={tx:.3f}, ty={ty:.3f}, tw={tw:.3f}, th={th:.3f}")

decoded_x = (sigmoid(tx) + col) * STRIDE   # hücre biriminden piksele çevirmek için stride ile çarp
decoded_y = (sigmoid(ty) + row) * STRIDE
decoded_w = anchor_w * np.exp(tw)
decoded_h = anchor_h * np.exp(th)
print(f"çözülen kutu: merkez ({decoded_x:.0f}, {decoded_y:.0f}), boyut {decoded_w:.0f}x{decoded_h:.0f}")
print("sigmoid merkezi hücrenin içinde tutuyor, exp ise boyutu anchor'a göre oranlıyor")
# Okuma: tx = 0 çünkü merkez hücrenin yatayda tam ortasında (sigmoid(0) = 0.5).
# ty = -1.099 çünkü merkez hücrenin üstten çeyreğinde (sigmoid(-1.099) = 0.25).
# tw = 0.143 küçük bir pozitif sayı: nesne anchor'dan biraz geniş (180 / 156 = 1.15, exp(0.143) = 1.15).


# ============================================================
# 5) ANCHOR'LARI VERİDEN BULMAK (k-means)
# ============================================================
# Anchor'ları elle seçmeyiz. Eğitim verisindeki tüm kutuların (genişlik, yükseklik) çiftlerini toplayıp
# k-means ile kümeleriz: bu kümelerin merkezleri anchor olur. (k = 3 ya da 9.)
# Burada normal k-means'ten farklı olarak uzaklık = 1 - IoU kullanılır. Öklid uzaklığı olsaydı büyük kutular
# küçüklerden çok daha büyük hata üretirdi. IoU ise oransal olduğu için her boyuta adil davranır.
rng = np.random.default_rng(0)
true_sizes = np.array([(40, 50), (120, 90), (250, 300)], dtype=float)   # veri yapay: 3 gerçek boyut grubu
group = rng.integers(0, 3, 300)
sizes = true_sizes[group] * rng.uniform(0.8, 1.25, (300, 2))             # her kutuya biraz rastgele sapma

centers = sizes[rng.choice(len(sizes), 3, replace=False)]   # rastgele 3 kutuyla başla
for _ in range(30):
    assignment = wh_iou(sizes, centers).argmax(axis=1)      # her kutuyu en benzer merkeze ata
    for k in range(3):
        if (assignment == k).any():
            centers[k] = np.median(sizes[assignment == k], axis=0)  # merkezi kümenin ortasına çek
centers = centers[np.argsort(centers[:, 0] * centers[:, 1])]
print("\n--- 5) Anchor'ları k-means ile bulmak ---")
print(f"gerçek merkezler: {true_sizes.tolist()}")
print(f"bulunanlar      : {np.round(centers).tolist()}")
print(f"ortalama en iyi IoU: {wh_iou(sizes, centers).max(axis=1).mean():.3f}")
# Ortalama IoU yüksekse anchor'lar verideki kutuları iyi temsil ediyor demektir.
# v8'den itibaren anchor kullanılmaz (anchor-free): ağ merkeze olan uzaklıkları doğrudan tahmin eder,
# böylece anchor seçmek, k-means çalıştırmak gibi bir ayar adımı ortadan kalkar.


# ============================================================
# 6) NMS (Non-Maximum Suppression)
# ============================================================
# Bir nesne birden çok hücreyi ve anchor'u "ben buradayım" diye uyandırır, aynı nesne için 3-4 kutu çıkar.
# Biz her nesne için TEK kutu isteriz. NMS şöyle çalışır:
#     1) kutuları skora göre büyükten küçüğe sırala
#     2) en yüksek skorlu kutuyu TUT
#     3) onunla IoU'su eşikten (genelde 0.5) büyük olan kutuları SİL (aynı nesneyi gösteriyorlar)
#     4) kalanlarla 2. adımdan devam et
# Gerçekte NMS her sınıf için ayrı yapılır (kedi kutusu köpek kutusunu silmesin).
# Eşik seçimi önemli: çok küçük olursa yan yana duran gerçek iki nesneden biri silinir,
# çok büyük olursa aynı nesne için çift kutu kalır.
boxes = np.array([(100, 100, 200, 200), (110, 105, 210, 205), (300, 50, 380, 150),
                  (105, 95, 195, 195), (305, 60, 385, 160)], dtype=float)
scores = np.array([0.90, 0.80, 0.70, 0.60, 0.50])


def nms(boxes, scores, iou_threshold=0.5):
    order = scores.argsort()[::-1]      # skorları büyükten küçüğe diz (indeks sırası)
    keep = []
    while len(order) > 0:
        first = order[0]                # kalanların en yüksek skorlusu
        keep.append(int(first))
        rest = order[1:]
        ious = np.array([box_iou(boxes[first], boxes[i]) for i in rest])
        order = rest[ious <= iou_threshold]   # eşiği aşanlar (aynı nesne) elenir, diğerleri sırada kalır
    return keep


kept = nms(boxes, scores)
print("\n--- 6) NMS ---")
print("0. kutu (skor 0.90) ile diğerlerinin IoU'su:")
for i in range(1, len(boxes)):
    print(f"  kutu {i}: {box_iou(boxes[0], boxes[i]):.3f}")
print(f"kalan kutular: {kept}")
# Okuma: 1. ve 3. kutu 0. kutuyla çok örtüşüyor (0.747 ve 0.818), aynı nesne, silinirler.
# 2. ve 4. kutu 0. kutudan uzakta (IoU 0), yani başka bir nesne. Ama 4. kutu 2. kutuyla örtüşüyor ve skoru
# daha düşük olduğu için (0.50 < 0.70) o silinir, 2. kutu kalır.
# Sonuçta 5 kutudan 2'si kalır: nesne başına 1 kutu. (YOLOv10 eğitimini öyle kurar ki NMS gerekmez.)


# ============================================================
# 7) EĞİTİM NASIL OLUYOR? (kod yok, anlatım)
# ============================================================
# Model rastgele sayılarla başlar. Her eğitim resminde doğru kutular bellidir. Şu adımlar tekrarlanır:
#     1) resim ağdan geçer, binlerce aday kutu çıkar
#     2) doğru kutular adaylara atanır (bu nesneyi hangi hücre/anchor tahmin etmeli?)
#     3) kayıp (loss) hesaplanır, üç parçadan oluşur:
#          - kutu kaybı: tahmin edilen kutu doğru kutudan ne kadar farklı (IoU tabanlı kayıplar)
#          - objectness kaybı: nesne olan yerde "var", olmayan yerde "yok" demeli
#          - sınıf kaybı: nesnenin sınıfını doğru bilmeli
#     4) ağdaki tüm sayılar kaybı azaltacak yönde biraz değiştirilir (CNN görevindeki kernel öğrenmesinin aynısı)
#     5) binlerce resim ve çok sayıda tur boyunca tekrar
# Önemli: resimlerin çoğu nesne içermeyen hücrelerden oluşur. Bu dengesizlik objectness kaybında
# özel olarak ele alınır, yoksa model "her yerde nesne yok" diyerek kolayca düşük kayıp elde eder.


# ============================================================
# 8) ÇIKARIM (TAHMİN) ADIMLARI: eğitilmiş modelle bir resim nasıl işlenir?
# ============================================================
#     1) resmi model boyutuna getir (416 ya da 640), piksel değerlerini 0-1 arasına çek
#     2) ağdan geçir, binlerce aday kutu al
#     3) kutuları çöz (bölüm 4)
#     4) skoru (objectness x sınıf olasılığı) düşük olanları at (örn. skor < 0.25)
#     5) NMS uygula (bölüm 6)
#     6) kutuları orijinal resim boyutuna geri ölçekle ve çiz
# Ultralytics bu adımların hepsini tek satırda yapar (bir sonraki görev):
#     from ultralytics import YOLO
#     model = YOLO("yolov8n.pt")        # n = nano, en küçük ve en hızlı model
#     results = model("resim.jpg")      # tespit
#
# DOĞRULUK ÖLÇÜSÜ (mAP): her sınıf için precision-recall eğrisinin altındaki alan (AP), sınıfların ortalaması = mAP.
# "mAP@0.5": tahmin, doğru kutuyla IoU >= 0.5 ise doğru sayılır. "mAP@0.5:0.95": IoU eşiği 0.5'ten 0.95'e kadar
# değiştirilip ortalama alınır, daha sıkı bir ölçüdür (COCO'nun standart metriği).


# ============================================================
# 9) GÖRSEL: grid, anchor ve NMS
# ============================================================
# Sol panel: ızgara, sorumlu hücre (sarı), doğru kutu (yeşil), 3 büyük anchor (gri), seçilen anchor (kırmızı).
# Orta panel: NMS öncesi 5 kutu. Sağ panel: NMS sonrası 2 kutu.
grid_panel = np.full((IMG_SIZE, IMG_SIZE, 3), 255, dtype=np.uint8)
cv2.rectangle(grid_panel, (col * STRIDE, row * STRIDE), ((col + 1) * STRIDE, (row + 1) * STRIDE), (180, 230, 255), -1)
for i in range(GRID + 1):
    cv2.line(grid_panel, (i * STRIDE, 0), (i * STRIDE, IMG_SIZE), (200, 200, 200), 1)
    cv2.line(grid_panel, (0, i * STRIDE), (IMG_SIZE, i * STRIDE), (200, 200, 200), 1)
cv2.rectangle(grid_panel, gt_box[:2], gt_box[2:], (0, 160, 0), 2)
cell_center = ((col + 0.5) * STRIDE, (row + 0.5) * STRIDE)
for k, (aw, ah) in enumerate(anchors[6:]):
    p1 = (int(cell_center[0] - aw / 2), int(cell_center[1] - ah / 2))
    p2 = (int(cell_center[0] + aw / 2), int(cell_center[1] + ah / 2))
    color = (0, 0, 220) if k + 6 == best else (150, 150, 150)
    cv2.rectangle(grid_panel, p1, p2, color, 1)
cv2.circle(grid_panel, (int(center_x), int(center_y)), 4, (0, 160, 0), -1)
cv2.putText(grid_panel, "grid + anchor (kirmizi = secilen)", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def nms_panel(selected, title):
    panel = np.full((IMG_SIZE, IMG_SIZE, 3), 255, dtype=np.uint8)
    for i in selected:
        x1, y1, x2, y2 = boxes[i].astype(int)
        cv2.rectangle(panel, (x1, y1), (x2, y2), (0, 0, 220), 2)
        cv2.putText(panel, f"{scores[i]:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(panel, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return panel


result = np.hstack([grid_panel, nms_panel(range(len(boxes)), "NMS oncesi (5 kutu)"),
                    nms_panel(kept, "NMS sonrasi (2 kutu)")])
cv2.imwrite(str(OUTPUT_DIR / "yolo_teorisi.png"), result)
show("YOLO teorisi", result)

cv2.destroyAllWindows()
print(f"\nçıktı kaydedildi: {OUTPUT_DIR}")
