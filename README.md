# ⚽ AI Destekli Futbol Analiz Aracı

Modern AI teknolojisi kullanarak sabit kamera ile çekilmiş halı saha maçlarını analiz eden masaüstü uygulaması.

## 🎯 Özellikler

- **YOLOv8 AI Modeli**: Oyuncu, top ve kale tespiti
- **ByteTrack Takip**: Nesneların gerçek zamanlı takibi
- **Otomatik Kale Tespiti**: İlk karede kaleyi otomatik bulur
- **Manuel Seçim**: Otomatik tespitler başarısızsa manuel kale seçimi
- **Canlı Skor Tablosu**: Görüntüye canlı skor eklenir
- **Gol Tespiti**: Top kale içine girdiğinde otomatik skor artırma
- **Gol Log'ları**: Tüm gollerin saati kaydedilir

## 🛠️ Teknoloji Stack

| Teknoloji | Kullanım |
|-----------|----------|
| **YOLOv8** | Nesne tespiti (top, oyuncu, kale) |
| **ByteTrack** | Nesnelerin takibi |
| **OpenCV (cv2)** | Video işleme ve görselleştirme |
| **Supervision** | YOLOv8 ve ByteTrack entegrasyonu |
| **NumPy** | Görüntü işleme |

## 📦 Kurulum

### 1. Gereksinimler
- Python 3.10+
- pip

### 2. Kütüphaneleri Kur

```bash
pip install ultralytics supervision opencv-python numpy
```

### 3. Kontrol Et
```bash
python test_setup.py
```

## 🚀 Başlama

### Ana Uygulama Çalıştırma
```bash
python main.py
```

**Program Akışı:**
1. Model yolunu soracak (boş Enter = yolov8n indirilir)
2. Video dosyasını seçmesi istenir
3. Video açılırsa ilk karede kale tespiti yapılır
4. Kale bulunamazsa manuel seçim yapabilirsiniz
5. Canlı analiz başlar ve 'Q' tuşuna basarak çıkabilirsiniz

### Demo Versiyonu
```bash
python main_demo.py
```

## 📝 Dosya Yapısı

```
fusball/
├── main.py              ✅ Ana uygulama (OpenCV Versiyonu)
├── main_opencv.py       📹 OpenCV Versiyonu (main.py ile aynı)
├── main_demo.py         🎯 Demo Versiyonu
├── test_setup.py        ✔️ Sistem Kontrol Testi
├── TCL_TK_COZUM.md      📖 Sorun Çözüm Rehberi
└── README.md            📚 Bu dosya
```

## 💡 Kullanım İpuçları

### Video Hazırlığı
✅ **En İyi Sonuçlar İçin:**
- Sabit kamera ile çekilmiş video
- Yüksek kaliteli ve aydınlı
- Kale net görülmeli
- Top tespiti için top belirgin olmalı

### Video Formatları
- MP4 (Önerilen)
- AVI
- MOV
- MKV

### Analiz Süresi
- 5 dakikalık video: ~10-15 saniye
- 10 dakikalık video: ~20-30 saniye
- (Bilgisayarınızın performansına göre değişir)

## 🎮 Kontrol Tuşları

| Tuş | İşlem |
|-----|-------|
| **Q** | Analiz durdurma |
| **ESC** | Pencereleri kapatma |
| **MOUSE** | Kale seçimi (fare ile sürükle) |

## ❌ Sorun Giderme

### Sorun: "Model yüklenmedi"
**Çözüm**: İnternet bağlantısını kontrol edin. YOLOv8n modeli ilk kez internet üzerinden indirilir.

### Sorun: "Video açılamadı"
**Çözüm**: Video dosya yolunu kontrol edin, özel karakterler sorun olabilir.

### Sorun: "Kale tespit edilemedi"
**Çözüm**: Video kalitesi veya aydınlanma yetersiz olabilir. Manuel olarak seçim yapın.

### Sorun: "Hiç gol tespit edilmedi"
**Çözüm**: Top tespiti sorunu olabilir. Video kalitesi yüksek olduğundan emin olun.

## 📊 Analiz Çıktısı

Analiz bittikten sonra:
- Toplam gol sayısı
- İşlenen kare sayısı
- Video süresi
- Tüm gollerin zamanı (saat:dakika:saniye)

Örnek:
```
⚽ Toplam Gol: 3
📹 İşlenen Kare: 5400
⏱️ Video Süresi: 00:03:00

🎯 GOL DETAYLARI:
   ⚽ GOL! - [00:00:45]
   ⚽ GOL! - [00:01:30]
   ⚽ GOL! - [00:02:15]
```

## 🔧 Gelişmiş Ayarlar

### Gol Cooldown Süresini Değiştir
[main.py](main.py) dosyasında şu satırı bulun:
```python
self.goal_cooldown = 5.0  # 5 saniye
```

### Frame İşleme Hızını Değiştir
[main.py](main.py) dosyasında şu satırı bulun:
```python
if self.frame_count % 5 == 0:  # Her 5. frame'i göster
```
(Büyük sayı = daha hızlı ama daha az hassas)

## 📸 YOLO Model Türleri

- **yolov8n.pt** (Nano - 6.2 MB) - Hızlı, az bellek ✅ *Varsayılan*
- **yolov8s.pt** (Small - 22 MB) - Daha iyi doğruluk
- **yolov8m.pt** (Medium - 50 MB) - Daha yüksek doğruluk
- **yolov8l.pt** (Large - 94 MB) - Çok yüksek doğruluk

Özel model kullanmak için:
```bash
# Modeli indir
python -c "from ultralytics import YOLO; YOLO('yolov8s.pt')"

# Programda seçin
python main.py
# Sorulan yerde modeli belirtin: C:\yolunuz\yolov8s.pt
```

## 📝 Hata Raporlama

Program hatası varsa:
1. Terminal çıktısını kontrol edin
2. Video dosyasını kontrol edin (geçerli format ve erişilebilir)
3. `test_setup.py` ile sistem testini çalıştırın

## 📄 Lisans

Bu proje eğitim ve kişisel kullanım amaçlıdır.

## 👨‍💻 Geliştirici Bilgileri

- **Framework**: Ultralytics, Supervision, OpenCV
- **Python Sürümü**: 3.10+
- **İşletim Sistemi**: Windows, Linux, macOS

## 🌟 Gelecek Planı

- [ ] Web tabanlı arayüz
- [ ] Oyuncu istatistikleri
- [ ] Sahada hareket analizi
- [ ] Pas analizi
- [ ] Oyuncu performans raporları

## 📞 Destek

Sorularınız veya önerileriniz için:
- Kode koşulsuz çalıştırın ve test edin
- Terminal çıktısını gözlemleyin
- Hata mesajlarını not alın

---

**⚽ Futbol Analizi Başlatmaya Hazırsınız!**

```bash
python main.py
```
