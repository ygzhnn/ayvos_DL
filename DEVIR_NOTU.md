# Devir notu (başka bir AI'a verilecek)

Bu dosyayı yeni asistana olduğu gibi ver ve "buradan devam edelim" de.

## Kişi ve çalışma biçimi
- Kullanıcı Yağız, stajyer. Türkçe konuşuyor. Staj görev listesinin DL sayfasını (`Staj görev listesi.xlsx`, teslim 18 Aralık 2026) sırayla bitiriyor.
- Mentor: Melek Hanım (haritayı o belirledi). Furkan Ulu daha kıdemli bir çalışma arkadaşı, ek iş veriyor.
- **Kod kuralları:** değişken ve fonksiyon adları İngilizce, yorumlar kısa ve insan gibi Türkçe. Öğretici uzun açıklamalar kodda değil sohbette. İstisna: `08_yolo_teorisi/yolo_teorisi.py` bilerek ayrıntılı yorumlu. Şu an 09–13'teki yorumların hepsi bilerek silindi, geri ekleme.
- **Anlatım:** Türkçe, somut sayısal örneklerle. Yağız kendi anladığını tekrar eder, yanlışsa açıkça düzelt. Dürüst ol: doğrulanmayanı doğrulanmış gibi sunma.
- **Çalışma tarzı** göreve göre değişir: "adım adım ben", "sen yap", "sen yaz ben incelerim". Sormadan karar verme, ama gereksiz de sorma.
- Commit'i Yağız kendisi atıyor. Silinen dosyaları (CALISMA_PLANI.md, SUNUM_OZETI.md, ANLATIM_OZETI.md, numpy_*.py) geri getirme.
- Görev bitince Yağız "tamamladım" ya da "tikle" der. O zaman `C:\Users\yagiz\Documents\GitHub\Planlar\data\plans.json` içinde ilgili görevin `"done"` değeri `true` yapılır (görev metni "16 · ..." gibi başlar).

## Ortam
- Windows 11, VS Code, PowerShell. Proje: `C:\Users\yagiz\Documents\GitHub\ayvos_DL` (venv içinde çalışıyor, `requirements.txt` var).
- Bilgisayarda RTX 5070 Ti (16 GB) var ama torch **CPU** sürümü kurulu (`2.15.0+cpu`). Yağız "şimdilik CPU, gerekirse GPU" dedi. GPU için Blackwell kartlar CUDA 12.8+ torch derlemesi ister.
- Test videosu: `data/15082604_2560_1440_30fps.mp4` (meydan, el kamerası gibi, kalabalık). Test resmi: `data/test.jpg` (2 kişi).
- Ultralytics 8.4.224, `lap` paketi gerekli (ByteTrack için).

## Yapılanlar (görev numaraları sheet'teki numaralar)
| Görev | Klasör | Durum |
|---|---|---|
| 9, 10+19, 11 teori (CNN, görev türleri, YOLO) | `06_cnn`, `07_gorev_turleri`, `08_yolo_teorisi` | bitti, tikli |
| 12 YOLO ile insan tespiti | `09_yolo_insan_tespiti` | bitti, tikli |
| 13 Kişi sayma | `10_kisi_sayma` | bitti, tikli |
| 14 Pose giriş | `11_pose_giris` | bitti, tikli |
| 15 Pose ile duruş tespiti | `12_durus_tespiti` | bitti, tikli |
| 16 Pozisyon süresi ve loglama | `13_sure_loglama` | bitti, tikli |

### Neyi nasıl yaptık
- **09:** `yolov8n.pt`, `classes=[0]` (sadece insan), `conf` eşiği, videoda FPS ölçümü (CPU ~79 FPS, sadece model süresi), karede en çok 19 kişi. Bus.jpg bölümü bilerek çıkarıldı.
- **10:** `model.track(frame, persist=True, classes=[0], tracker="bytetrack.yaml")`. Karede en çok 22, ortalama 14.1 kişi. 53 ID, en az 15 karede görünen 38 tekil kişi (tahmin, ID değişimi sayıyı şişirir).
- **11:** `yolov8n-pose.pt`, 17 COCO noktası, `keypoints.xy` (kişi, 17, 2) ve `keypoints.conf`.
- **12:** diz açısı (kalça-diz-ayak bileği) < 130° ise oturuyor. Kalça merkezi son 15 karede (0.5 sn) kutu boyunun %12'sinden fazla gittiyse yürüyor. Bacak görünmüyorsa belirsiz. Çıktı: ayakta 535, yürüyor 418, belirsiz 91 (kişi-kare).
- **13:** her ID için poz başına kare sayısı, süre = kare / fps. 15 kareden kısa ID'ler elenir. `outputs/poz_sureleri.csv` ve `.json`. İlk 14 karede yürüme bilinmediği için `bilinmiyor` etiketi var. Son koşu: 217 kare, 30 fps, 7.2 sn, 13 ID'den 11'i loglandı.

## Bilinen sınırlar (dürüstçe söylenmeli)
- Oturma kuralı hiç doğrulanmadı (videoda "oturuyor" çıkan yok).
- Eşikler (130°, %12, conf 0.5, 15 kare) mantıkla seçildi, kalibre edilmedi.
- Yürüme kuralı sabit kamera varsayıyor. Kameraya doğru yürüyen kişi durağan görünür.
- Kişi sayısı kesin değil. ByteTrack görünüme (ReID) bakmıyor, kapanma ve kesişmede ID değişebilir.
- YOLO kareyi 640'a küçültüyor, uzaktaki küçük insanlar kaçıyor.
- Doğruluk etiketli veriyle ölçülmedi.
- `model.track` tracker argümanı verilmeden çağrılınca videoda çok daha az kutu döndü (nedeni araştırılmadı), o yüzden hep `tracker="bytetrack.yaml"` yazıyoruz.

## Yapılacaklar (plan: `Planlar/data/plans.json`)
Yağız plana göre yaklaşık 2 gün geride. 6 Aralık tampon günü. İstenirse takvim yeniden düzenlenebilir.
1. **17 · Video Üzerine Bilgi Bastırma:** kişi başına poz + süre yazısı, gerçek zamanlı (4 Ara planlıydı, başlanmadı).
2. **18 · Gerçek Zamanlı Kişi Sayımı + Poz Takibi:** 13 ile 17'yi birleştir, FPS ölç (5 Ara).
3. **Kendi proje fikrini seç** (en geç 5 Ara'ydı, gecikti).
4. 20 OpenCLIP ve 21 DINOv2 araştırması (iki kısa not), 23–34 OCR görevleri (Tesseract, Türkçe, temizleme, post-processing, alan çıkarımı, tablo), 22 kendi proje (tasarım, geliştirme, dökümantasyon), 18 Aralık teslim.

### Açık küçük işler
- `08_yolo_teorisi` yorumlarına sürüm farkı açıklamaları eklenebilir.
- İstenirse `imgsz=1280` ile küçük insan testi, `data/oturan.jpg` ile oturma kuralı doğrulaması, diz açılarını yazdırıp eşik kalibrasyonu, GPU torch kurulumu ve CPU/GPU FPS karşılaştırması, YOLOv8 yerine v11 denemesi.
- Eski `tepsi_sayimi/tepsi_sayimi.xlsx` güncel değil, silinebilir ya da `.gitignore`'a eklenebilir.

## Ek iş: Furkan'ın tepsi/kişi sayımı
- Google Drive klasöründeki 234 videodan 10:00–14:00 arası olanlarda gelen kişi ve tepsi sayısı. Model sayımı değil, **Yağız elle sayıp** Excel'e yazıyor.
- Dosya: `C:\Users\yagiz\Desktop\tepsi_sayimi.xlsx` (234 satır, "Video Ad" sütunu, birleşik "Sayım" sütunu, not sütunu, TOPLAM formülü). Yeni ve eski dosyalar ayrı, Desktop'taki güncel olan.
- **Eksik:** video adları boş. Drive klasörü özel olduğu için AI erişemiyor. Yağız ad listesini (Furkan'dan, Apps Script, Drive for Desktop ya da dışa aktarma ile) metin dosyası olarak verirse adlar ada göre sıralanıp A sütununa 5. satırdan itibaren yazılır. Desktop'taki `Yeni Metin Belgesi.txt` içinde 235 bağlantı var ama ad yok.
- Videolar farklı Gmail'de açılıyor; doğru hesapla (yagizhanasl) açmak için Drive'da hesap değiştirme gerekiyor.

## Toplantı (hafta sonu özeti) için hazırlanan anlatımlar
Teknik anlatım metni sohbette verildi: YOLO teorisi (grid, anchor, kutu çözme, IoU, NMS, mAP, sürümler), v8 çıktı derinliği (4 + sınıf sayısı, tespitte 84, pose'ta 56), ByteTrack'in iki aşamalı eşlemesi (≥0.25 ve 0.1–0.25, maliyet = 1 − IoU×skor, eşik 0.8 ve 0.5, 30 kare tampon, Kalman). Gerekirse yeniden üretilebilir.
