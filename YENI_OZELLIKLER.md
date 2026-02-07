# 🚀 YENİ ÖZELLİKLER - v2.0

## ✨ Eklenen Özellikler

### 1. 📸 **Video Kalitesi İyileştirme**
- **Bilateral Filtering**: Gürültü azaltma
- **CLAHE**: Kontrast artırma (arka plandaki oyuncuları daha görünür kılar)
- **Sharpening**: Detay netliği artırma
- **Otomatik dengeleme**: Tüm filtreler dinamik olarak uygulanır

**Sonuç**: 
- ✅ Arka plandaki oyuncular daha net görünür
- ✅ Kötü aydınlanma da daha iyi işlenir
- ✅ Top tespiti daha doğru olur

### 2. ⚽ **Top Takibi (Ball Tracking)**
- Top tespit edildiğinde **izinin kaydedilir** (trail)
- Son 30 frame'de topun izini gösterir
- Renk: **Turuncu → Sarı** gradiyenti
- Kalınlık: Dinamik olarak değişir

**Görmek için**:
- Video oynatılırken top izine bakın
- "⚽ TOP TESPİT EDİLDİ" mesajı görünür
- Skor tablosunda "Ball: DETECTED" gösterilir

### 3. 🎯 **4-Nokta Kale Seçimi (Polygon)**
- **Manuel seçim**: 4 köşe noktasıyla kale sınırı belirlenir
- **Daha esnek**: Dikdörtgen olmayan kale alanlarını seçebilirsiniz
- **Hassas tespit**: cv2.pointPolygonTest() ile piksel-perfect gol tespiti
- **Görsel işaretleme**: 4 nokta ekranda numaralandırılarak gösterilir

**Seçim Sırası**:
1. Üst-sol köşe
2. Üst-sağ köşe  
3. Alt-sağ köşe
4. Alt-sol köşe

**Ekranda Gösterilen**:
- ✅ Sarı çokgen (kale alanı)
- ✅ 4 küçük daire (nokta konumları)
- ✅ Numaralar (1-4)

### 4. 🤖 **İyileştirilmiş AI Kale Tespiti**
- Frame **otomatik iyileştirilir** → AI daha iyi tespit yapabilir
- **Düşük confidence threshold** (0.3) → daha hassas tespit
- Başarısızlık durumunda **manuel 4-nokta seçim**
- Tespit başarısı sürü yazısı ile gösterilir

## 🎮 Kullanım

### Program Akışı

```
1. MODEL SEÇ
   └─ Boş Enter = yolov8n

2. VİDEO SEÇ
   └─ Dosya seçici açılır

3. KALEYİ AYARLA
   ├─ AI tespiti denenir
   └─ Başarısız → 4 noktayı manüel seçersiniz

4. KALE SEÇME (Manual)
   ├─ 1. ÜSTE-SOL tıkla
   ├─ 2. ÜSTE-SAĞ tıkla
   ├─ 3. ALTSA-SAĞ tıkla
   ├─ 4. ALTS-SOL tıkla
   └─ Seçim otomatik tamamlanır

5. ANALİZ BAŞLA
   ├─ Kale alanı çokgen olarak gösterilir
   ├─ Top hareket izleri görünür
   ├─ Skor gerçek zamanlı güncellenir
   └─ 'Q' = Çık

6. SONUÇ
   └─ Toplam gol + zamanları yazılır
```

### Kontrol Tuşları

| Tuş | İşlem |
|-----|-------|
| **Mouse Tıkla** | Kale noktası seçimi |
| **Q** | Analiz durdurma |
| **ESC** | Pencereleri kapatma |

## 📊 Ekran Gösterimi

```
┌─────────────────────────────────────────┐
│ ⚽ AI FUTBOL ANALİZİ - CANLI             │
├─────────────────────────────────────────┤
│                                           │
│    [Video Oynatılıyor]                   │ CANLI SKOR
│    - Oyuncular: Yeşil kutular           │ ────────
│    - Topart Kale: Turuncu çizgi         │ │ 2 - 1 │
│    - Top izleri: Sarı çizgi             │ ────────
│    - Kale Çokgen: Sarı sınır            │
│                                           │
│  Zaman: 00:05:30 | Kare: 8250            │
│  ⚽ TOP TESPİT EDİLDİ                    │
│                                           │
└─────────────────────────────────────────┘
```

## 🔧 Ayarlanabilir Parametreler

### [main.py](main.py) içinde:

```python
# Top trail maksimum uzunluğu (satır ~35)
self.max_trail_length = 30  # Değiştir: 15 = daha kısa iz, 60 = daha uzun iz

# Gol cooldown süresi (satır ~37)
self.goal_cooldown = 5.0  # Değiştir: 3.0 = daha hassas, 10.0 = daha toleranslı

# AI confidence threshold (satır ~100)
conf=0.3  # Değiştir: 0.1 = çok hassas, 0.7 = çok katı
```

## 🎨 Renkler

| Eleman | Renk | Anlamı |
|--------|------|--------|
| Oyuncu | **Yeşil** | Tespit edilen kişiler |
| Kale Çokgen | **Sarı** | Gol alanı sınırı |
| Kale Noktaları | **Sarı Daireler** | 4 köşe noktası |
| Top İzi | **Turuncu→Sarı** | Topun hareketi |
| Skor Paneli | **Mavi/Yeşil** | Anlık skorlar |

## ⚡ Performans İpuçları

### Yavaş Çalışıyorsa:

1. **max_trail_length azalt**:
   ```python
   self.max_trail_length = 15  # Varsayılan: 30
   ```

2. **Her 5. kare yerine her 10. kareyi işle**:
   [main.py](main.py) içinde:
   ```python
   if self.frame_count % 10 == 0:  # Varsayılan: % 5
   ```

3. **Daha küçük model kullan**:
   ```bash
   python main.py
   # Sorulandığında: yolov8n (nano - hızlı)
   ```

### Hızlı Çalışıyorsa:

1. **Her 2. kareyi işle** (daha hassas):
   ```python
   if self.frame_count % 2 == 0:
   ```

2. **max_trail_length artır**:
   ```python
   self.max_trail_length = 60
   ```

## 🐛 Sorun Giderme

### Kale hala tespit edilmiyor:
✅ **Manuel olarak 4 nokta seçin**
- Program otomatik olarak istemde bulunacak
- Mouse ile hassas seçim yapabilirsiniz

### Top takibi çalışmıyor:
✅ **Video kalitesi yetersiz** olabilir
- Daha iyi aydınlanmaya sahip video deneyin
- Kalınlıkları ayarlayın

### Gol çok/az sayılıyor:
✅ **Cooldown süresini ayarlayın**
- Daha sık sayılması: `self.goal_cooldown = 2.0`
- Daha nadir: `self.goal_cooldown = 10.0`

## 📈 Gelecek Versiyonlar

- [ ] İki kale tespiti (Takım A ve B)
- [ ] Oyuncu istatistikleri
- [ ] Hız analizi (top hızı)
- [ ] Sahada bölge analizi
- [ ] Web gösterge tablosu

## 🎬 Test Edilmiş Videolar

✅ **Tavsiye edilen**:
- Sabit kamera
- 1080p+ kalite
- İyi aydınlanma
- 3-10 dakika uzunluğu

⚠️ **Sorun olabilir**:
- Hareketli kamera
- Düşük kalite (<480p)
- Kötü aydınlanma (karanlık)
- Çok kısa (<30 sn)

---

**Yeni v2.0 ile futbol analiziniz daha iyi olacak!** 🎉⚽

Başlamak için: `python main.py`
