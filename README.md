# ⚽ Fusball - AI-Powered Futsal Match Analysis

Futsal maçlarını otomatik olarak analiz eden, gol tespiti ve oyuncu takibi yapan AI destekli masaüstü uygulaması.

## 🌟 Özellikler

- ✅ **Otomatik Kurulum**: Virtual environment ve tüm kütüphaneler otomatik yüklenir
- 🎯 **Gol Tespiti**: İki kale için otomatik gol algılama
- 🏃 **Oyuncu Takibi**: ByteTrack ile oyuncu ID'leri ve hareket izleri
- ⚪ **Beyaz Top Takibi**: HSV renk filtreleme ile özel beyaz top tespiti
- 🎨 **Görüntü İyileştirme**: CLAHE, denoising, sharpening ile kalite artırma
- 🚀 **GPU Desteği**: CUDA varsa otomatik GPU ile hızlı işleme
- 🎮 **Otomatik Kale Tespiti**: 
  - AI model ile otomatik tespit
  - Beyaz çizgilerden tespit
  - Saha çizgileri ile kale oluşturma
  - Manuel 4-nokta seçim

## 📋 Gereksinimler

- Python 3.8+
- (Opsiyonel) NVIDIA GPU + CUDA 11.8+ hızlı işleme için

## 🚀 Kurulum ve Çalıştırma

**Tek komutla başlat:**

```bash
python main.py
```

Program otomatik olarak:
1. Virtual environment oluşturur
2. Tüm kütüphaneleri yükler (PyTorch, YOLO, OpenCV, vb.)
3. GPU/CPU tespit eder
4. Uygulamayı başlatır

## 🎮 Kullanım

1. Programı başlat: `python main.py`
2. Video dosyasını seç
3. Kale alanlarını belirle (otomatik veya manuel)
4. Analizi izle!

### Kısayol Tuşları

- **Q** veya **ESC**: Analizi durdur
- **Sol-Tık**: Kale noktası ekle (manuel seçimde)
- **Sağ-Tık**: Son noktayı sil (manuel seçimde)

## 📊 Özellikler Detay

### AI Model
- **YOLOv8 Large**: Maksimum doğruluk için
- **Fallback**: Medium → Nano modellere otomatik geçiş
- **GPU Hızlandırma**: CUDA desteği ile 5-10x hızlı

### Top Tespiti
- Dual sistem: YOLO + HSV beyaz renk tespiti
- Çok küçük toplar için optimizasyon (30-7000px²)
- Dairesellik kontrolü (>0.3)

### Oyuncu Takibi
- ByteTrack ile sürekli ID takibi
- Minimum boyut filtresi (15x8px, 200px²)
- Hareket izi gösterimi (20 nokta)

### Kale Tespiti Metodları
1. **AI Model**: YOLOv8 ile otomatik tespit
2. **Beyaz Çizgiler**: HSV ile beyaz direktler
3. **Saha Çizgileri**: Yan çizgilerin kesişimi
4. **Manuel**: 4-nokta polygon seçimi

## 🛠️ Teknik Detaylar

### Görüntü İyileştirme Pipeline
- CLAHE kontrast iyileştirme (8.0 clipLimit)
- Fast NL Means denoising
- Bilateral filtering
- Unsharp masking
- Gamma correction (1.25)
- Multi-pass sharpening

### Performans
- Her 5. frame işlenir (optimal hız/kalite)
- GPU ile: ~15-20 FPS
- CPU ile: ~5-10 FPS

## 📁 Proje Yapısı

```
fusball/
├── main.py              # Ana uygulama (otomatik setup + GPU)
├── main_opencv.py       # OpenCV versiyonu
├── main_pyqt.py         # PyQt5 versiyonu
├── main_demo.py         # Demo versiyonu
├── .gitignore          # Git ignore dosyası
├── .venv/              # Virtual environment (otomatik)
└── README.md           # Bu dosya
```

## 🔧 Manuel Kurulum (Opsiyonel)

```bash
# Repoyu klonla
git clone https://github.com/ceyhh/fusball.git
cd fusball

# Virtual environment manuel oluşturma
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac

# Kütüphaneleri manuel yükleme
pip install ultralytics supervision opencv-python numpy
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Çalıştır
python main.py
```

## 🎯 Kullanım Örnekleri

### Basit Kullanım
```bash
python main.py
```

### Demo Versiyonu (Hafif)
```bash
python main_demo.py
```

### Windows Hızlı Başlatma
```bash
RUN.bat
```

## 📝 Lisans

MIT License

## 👨‍💻 Katkıda Bulunma

1. Fork yapın
2. Feature branch oluşturun (`git checkout -b feature/AmazingFeature`)
3. Commit yapın (`git commit -m 'Add some AmazingFeature'`)
4. Push edin (`git push origin feature/AmazingFeature`)
5. Pull Request açın

## 🐛 Sorun Bildirimi

Sorunları [Issues](https://github.com/ceyhh/fusball/issues) bölümünden bildirebilirsiniz.

## 🎯 Gelecek Özellikler

- [ ] Pas analizi ve görselleştirme
- [ ] Isı haritası (heatmap)
- [ ] Video export özelliği
- [ ] Takım formasyonu analizi
- [ ] Gerçek zamanlı stream desteği
- [ ] Web arayüzü
- [ ] Çoklu kamera desteği

## 📞 İletişim

GitHub: [@ceyhh](https://github.com/ceyhh)

---

⭐ Projeyi beğendiyseniz yıldız vermeyi unutmayın!