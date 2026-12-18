# Ayvos Görüntü İşleme ve Derin Öğrenme Stajı

Staj boyunca yaptığım çalışmalar: OpenCV temelleri, klasik görüntü işleme, CNN ve YOLO, insan tespiti / sayma / poz takibi ve OCR.
Her klasör bir konu; içinde çalışan kod ve `outputs/` klasöründe o kodun ürettiği sonuçlar var.

## Klasörler

### Görüntü işleme temelleri

| Klasör | Konu |
|---|---|
| `01_opencv_giris` | Resim ve video okuma / gösterme / kaydetme, temel işlemler |
| `02_gaussian_blur` | `cv2.GaussianBlur` ve parametreleri, kernel grafiği |
| `03_gaussian_kendin_yaz` | Gaussian blur'u sıfırdan yazmak |
| `04_geleneksel_yontemler` | Eşikleme, Canny kenar bulma, morfolojik işlemler |
| `05_keypoint_ozellik` | SIFT, ORB ve özellik eşleştirme |
| `06_cnn` | Convolution, ReLU, pooling, softmax: NumPy ile sıfırdan CNN |

### YOLO, insan tespiti ve poz

| Klasör | Konu |
|---|---|
| `08_yolo_teorisi` | Grid, anchor box, kutu çözme, NMS (NumPy ile) |
| `09_yolo_insan_tespiti` | Hazır YOLO modeliyle resimde ve videoda insan tespiti |
| `10_kisi_sayma` | Kare başına sayım + ByteTrack ile tekil kişi sayısı |
| `11_pose_giris` | YOLO pose ile iskelet (keypoint) tespiti |
| `12_durus_tespiti` | Oturma / ayakta / yürüme tespiti |
| `13_sure_loglama` | Her kişinin hangi pozda ne kadar kaldığı (CSV / JSON) |
| `14_bilgi_bastirma` | Kişinin üstüne pozu ve süresini yazan video |
| `15_sayim_poz_takibi` | Sayım ve poz takibinin birlikte çalıştığı uygulama |

### OCR

| Klasör | Konu | Sonuç |
|---|---|---|
| `16_tesseract` | Tesseract ile temel OCR | |
| `17_ocr_temizleme` | OCR öncesi görüntü temizleme (gölge, gürültü, eğim, eşik) ve her adımın katkısı | |
| `18_belge_okuma` | Belge okuma uygulaması: resim → temizleme → OCR → TXT + JSON | |
| `19_ocr_kutu` | Her kelimenin kutusunu güvene göre renkli çizmek | |
| `20_ocr_regex` | OCR çıktısını regex ile düzeltme (boşluk, tarih, e-posta) | doğruluk 0.99 → 1.000 |
| `21_ocr_levenshtein` | Levenshtein uzaklığıyla kelime düzeltme | 0.908 → 0.962 |
| `22_ocr_alan` | Ad, TC kimlik no, tarih, e-posta çıkarma ve doğrulama | 4/5 alan geçerli |
| `23_ocr_nlp` | Etiketsiz resmi yazıda kurum adı ve adres bulma | 8/8 |
| `24_ocr_form` | Eğik çekilmiş form fotoğrafını şablona hizalayıp okuma (ORB + homografi) | 21/21 alan |
| `25_ocr_tablo` | Tablo çizgilerini bulup hücreleri ayrı ayrı okuma | 35/35 hücre |

## Kurulum

Python 3.12 ile denendi.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**OCR için ayrıca:**

1. Tesseract programını kur (Windows: `winget install UB-Mannheim.TesseractOCR`). Kod önce `PATH`'e, bulamazsa `C:\Program Files\Tesseract-OCR\` klasörüne bakar.
2. Proje kökünde `tessdata/` klasörü aç ve içine [tesseract-ocr/tessdata](https://github.com/tesseract-ocr/tessdata) deposundan `tur.traineddata` ile `eng.traineddata` dosyalarını koy. Dosyalar büyük olduğu için depoda yok; kod onları `TESSDATA_PREFIX` ile bu klasörden okur.

**YOLO modelleri** (`yolov8n.pt`, `yolov8n-pose.pt`) ilk çalıştırmada kendiliğinden indirilir.

## Veri

- `data/test.jpg`: 01–06, 09 ve 11'in kullandığı resim.
- `data/ocr/`: OCR görevlerinin sentetik örnek belgeleri, form ve tablo resimleri ve karşılaştırma için doğru metinler.
- **Video depoda yok** (boyutu büyük). 09–15 `data/15082604_2560_1440_30fps.mp4` dosyasını okur; içinde insan olan herhangi bir videoyu bu adla `data/` klasörüne koymak yeterli.

## Çalıştırma

Bütün kodlar proje kökünden çalıştırılır:

```bash
python 10_kisi_sayma/kisi_sayma.py
python 18_belge_okuma/belge_oku.py data/ocr/belge_foto.jpg
python 24_ocr_form/form_oku.py
```

Her dosyanın başındaki açıklamada ne yaptığı ve varsa ek seçenekleri (`--limb`, `--radius`, `--image` gibi) yazıyor. Sonuçlar o klasörün `outputs/` klasörüne, çalışma kayıtları `outputs/calisma.log` dosyasına yazılır.

OCR görevlerinin bir kısmı öncekilerin çıktısını kullanır: 20, 16–18'in; 22, 16 ve 20'nin; 23, 18'in çıktısını okur. Depodaki `outputs/` klasörlerinde bu çıktılar hazır olduğu için her biri tek başına da çalışır.
