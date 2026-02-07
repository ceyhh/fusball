"""
⚽ AI Destekli Futbol Analiz Aracı - Test Script
Çalışmayı kontrol etmek için minimal test
"""

import sys
from pathlib import Path

print("="*70)
print("⚽ AI FUTBOL ANALİZ ARACI - KONTROL TESTI")
print("="*70)

# Kütüphaneler kontrol
print("\n📦 Kütüphaneler Kontrol Ediliyor...")
print("-" * 70)

kütüphaneler = {
    'cv2': 'OpenCV',
    'numpy': 'NumPy',
    'supervision': 'Supervision',
    'ultralytics': 'Ultralytics YOLO'
}

eksik = []
for module, name in kütüphaneler.items():
    try:
        __import__(module)
        print(f"✅ {name:25} - Yüklü")
    except ImportError:
        print(f"❌ {name:25} - EKSIK!")
        eksik.append(name)

if eksik:
    print("\n" + "!"*70)
    print("❌ EKSIK KÜTÜPHANELER!")
    print("!"*70)
    print("\nKurulum komutu:")
    print("pip install ultralytics supervision opencv-python numpy")
    sys.exit(1)

print("\n✅ TÜM KÜTÜPHANELER BAŞARILI!")

# Model kontrol
print("\n🤖 Model Test Ediliyor...")
print("-" * 70)

try:
    from ultralytics import YOLO
    print("⏳ YOLOv8n modeli ilk kez indiriliyoruz (ilk çalıştırmada biraz zaman alır)...")
    model = YOLO("yolov8n.pt")
    print("✅ Model başarıyla yüklendi!")
    print(f"   Model sınıfları: {len(model.names)} adet")
    print(f"   Örnek sınıflar: {', '.join(list(model.names.values())[:5])}")
except Exception as e:
    print(f"❌ Model yükleme hatası: {str(e)}")
    sys.exit(1)

# Test görüntüsü oluştur
print("\n🖼️ Test Görüntüsü İşleniyor...")
print("-" * 70)

try:
    import cv2
    import numpy as np
    
    # Basit test görüntüsü
    test_img = np.zeros((640, 640, 3), dtype=np.uint8)
    cv2.rectangle(test_img, (100, 100), (500, 500), (255, 0, 0), -1)
    
    results = model(test_img, verbose=False)
    print("✅ Model test görüntüsü üzerinde çalışıyor!")
    
except Exception as e:
    print(f"❌ Test görüntüsü işleme hatası: {str(e)}")
    sys.exit(1)

# Supervision test
print("\n📍 Supervision ByteTrack Test Ediliyor...")
print("-" * 70)

try:
    import supervision as sv
    tracker = sv.ByteTrack()
    print("✅ ByteTrack başarıyla yüklendi!")
except Exception as e:
    print(f"❌ ByteTrack hatası: {str(e)}")
    sys.exit(1)

# Dosya yapısı kontrol
print("\n📁 Dosya Yapısı Kontrol Ediliyor...")
print("-" * 70)

script_dir = Path(__file__).parent

dosyalar = {
    'main.py': 'Tkinter Versiyonu',
    'main_pyqt.py': 'PyQt5 Versiyonu',
    'main_opencv.py': 'OpenCV Versiyonu',
    'main_demo.py': 'Demo Versiyonu'
}

for dosya, aciklama in dosyalar.items():
    dosya_path = script_dir / dosya
    if dosya_path.exists():
        size_kb = dosya_path.stat().st_size / 1024
        print(f"✅ {dosya:20} ({aciklama:25}) - {size_kb:.1f} KB")
    else:
        print(f"❌ {dosya:20} - BULUNAMADI!")

print("\n" + "="*70)
print("✅ TÜM TESTLER BAŞARILI!")
print("="*70)

print("\n📝 KULLANIMINA BAŞLAMA:")
print("-" * 70)
print("""
1. OPENCV VERSIYONUNU ÇALIŞTIRUN:
   python main_opencv.py
   
   - Video yolu soracak
   - Model yolu soracak (boş bırakabilirsiniz)
   - Kale tespit edecek
   - Canlı analizi gösterecek

2. DEMO VERSIYONUNU ÇALIŞTIRUN:
   python main_demo.py
   
   - Daha basit interface
   - Başlangıç için uygun

3. VİDEO DOSYASI HAZIRLAYIN:
   - Halı saha maç videosu
   - MP4, AVI, MOV, MKV formatlarında
   - Sabit kamera gerekli (en iyisi)

4. ANALIZ BAŞARISI İÇİN İPUÇLARI:
   ✓ Video kalitesi yüksek olmalı
   ✓ Aydınlanma iyi olmalı
   ✓ Kale net görülmeli
   ✓ İlk karede kale görünmeli
   ✓ Top tespiti için net görünmeli
""")

print("="*70)
print("✅ Hazırsınız! Başlamak için: python main_opencv.py")
print("="*70)
