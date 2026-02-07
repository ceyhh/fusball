"""
AI Destekli Futbol Analiz Aracı - Demo Versiyonu
Sabit kamera ile çekilmiş halı saha maçlarını analiz eden basit uygulaması
Demo video veya test dosyası olmadan çalışır
"""

import cv2
import numpy as np
from datetime import timedelta
from pathlib import Path
import time
import sys

try:
    from ultralytics import YOLO
    import supervision as sv
except ImportError:
    print("❌ Gerekli kütüphaneler eksik!")
    print("Kurulum komutu:")
    print("pip install ultralytics supervision opencv-python")
    sys.exit(1)


class FootballAnalyzer:
    """Futbol Analiz Sınıfı"""
    
    def __init__(self):
        self.video_path = None
        self.model = None
        self.goal_roi = None
        self.team_a_score = 0
        self.team_b_score = 0
        self.last_goal_time = 0
        self.goal_cooldown = 5.0
        self.tracker = None
        self.frame_count = 0
        self.fps = 30
        self.goals_log = []
        
    def load_model(self, model_path=None):
        """Model yükle"""
        try:
            if model_path and Path(model_path).exists():
                print(f"🤖 Model yükleniyor: {model_path}")
                self.model = YOLO(model_path)
            else:
                print("🤖 Varsayılan YOLOv8n modeli yükleniyor...")
                self.model = YOLO("yolov8n.pt")
            
            print("✅ Model başarıyla yüklendi!")
            return True
            
        except Exception as e:
            print(f"❌ Model yüklenemedi: {str(e)}")
            return False
    
    def select_video_interactive(self):
        """İnteraktif video seçimi"""
        print("\n" + "="*60)
        print("📁 VIDEO SEÇİMİ")
        print("="*60)
        
        # Windows dosya seçici kütüphanesi
        try:
            import tkinter as tk
            from tkinter import filedialog
            
            root = tk.Tk()
            root.withdraw()
            
            video_path = filedialog.askopenfilename(
                title="Video Dosyası Seç",
                filetypes=[
                    ("Video Dosyaları", "*.mp4 *.avi *.mov *.mkv"),
                    ("Tüm Dosyalar", "*.*")
                ]
            )
            root.destroy()
            
            if video_path:
                self.video_path = video_path
                print(f"✅ Video yüklendi: {Path(video_path).name}")
                return True
                
        except Exception as e:
            print(f"⚠️ Grafik seçici kullanılamadı: {str(e)}")
        
        # Manuel yol girişi
        print("\nManuel yol girişi:")
        video_path = input("Video dosyasının tam yolunu girin: ").strip().strip('"')
        
        if Path(video_path).exists():
            self.video_path = video_path
            print(f"✅ Video yüklendi: {Path(video_path).name}")
            return True
        else:
            print("❌ Video dosyası bulunamadı!")
            return False
    
    def select_video_direct(self, video_path):
        """Doğrudan video dosyası seç"""
        if Path(video_path).exists():
            self.video_path = video_path
            print(f"✅ Video yüklendi: {Path(video_path).name}")
            return True
        else:
            print(f"❌ Video dosyası bulunamadı: {video_path}")
            return False
    
    def auto_detect_goal(self, frame):
        """Otomatik kale tespiti"""
        print("\n🎯 Kale otomatik tespit ediliyor...")
        
        try:
            results = self.model(frame, verbose=False)[0]
            class_names = results.names
            
            goal_keywords = ['goal', 'goalpost', 'net', 'kale', 'ball']
            goal_id = None
            
            for class_id, class_name in class_names.items():
                if any(keyword in class_name.lower() for keyword in goal_keywords):
                    goal_id = class_id
                    break
            
            if goal_id is not None:
                boxes = results.boxes
                for box in boxes:
                    if int(box.cls[0]) == goal_id:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        self.goal_roi = (x1, y1, x2 - x1, y2 - y1)
                        print(f"✅ Kale otomatik tespit edildi: {self.goal_roi}")
                        return True
            
            print("⚠️ Kale otomatik tespit edilemedi, manuel seçim yapılacak...")
            return False
            
        except Exception as e:
            print(f"⚠️ Kale tespiti sorunu: {str(e)}")
            return False
    
    def manual_goal_selection(self, frame):
        """Manuel kale seçimi"""
        print("\n👆 Lütfen kale bölgesini fare ile seçin...")
        print("   (Seçim yapmak için: sol tıklayıp sürükleyin)")
        print("   (İptal: ESC | Onayla: SPACE veya ENTER)")
        
        try:
            clone = frame.copy()
            cv2.namedWindow("Kale Bölgesini Seçin", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Kale Bölgesini Seçin", 1280, 720)
            
            self.goal_roi = cv2.selectROI("Kale Bölgesini Seçin", clone, fromCenter=False)
            cv2.destroyWindow("Kale Bölgesini Seçin")
            
            if self.goal_roi[2] > 0 and self.goal_roi[3] > 0:
                print(f"✅ Kale manuel olarak seçildi: {self.goal_roi}")
                return True
            else:
                print("❌ Geçerli bir bölge seçilmedi!")
                return False
        except Exception as e:
            print(f"❌ Kale seçim hatası: {str(e)}")
            return False
    
    def process_video(self):
        """Video işleme ana fonksiyonu"""
        if not self.video_path or not self.model:
            print("❌ Video veya model yüklenmedi!")
            return
        
        print("\n" + "="*60)
        print("🎬 VİDEO ANALİZİ BAŞLIYOR")
        print("="*60)
        
        cap = cv2.VideoCapture(self.video_path)
        
        if not cap.isOpened():
            print("❌ Video açılamadı!")
            return
        
        # Video bilgileri
        self.fps = int(cap.get(cv2.CAP_PROP_FPS))
        if self.fps == 0:
            self.fps = 30
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / self.fps
        
        print(f"📹 FPS: {self.fps}")
        print(f"📹 Toplam Kare: {total_frames}")
        print(f"📹 Süre: {str(timedelta(seconds=int(duration)))}")
        
        # İlk kareyi al ve kale tespiti yap
        ret, first_frame = cap.read()
        if not ret:
            print("❌ İlk kare okunamadı!")
            return
        
        # Kale tespiti
        if not self.auto_detect_goal(first_frame):
            if not self.manual_goal_selection(first_frame):
                print("⚠️ Kale seçimi yapılmadı. Varsayılan sağ üst bölge kullanılacak.")
                h, w = first_frame.shape[:2]
                self.goal_roi = (int(w * 0.7), 0, int(w * 0.3), int(h * 0.3))
        
        # Video başa sar
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        # ByteTrack başlat
        self.tracker = sv.ByteTrack()
        self.frame_count = 0
        
        print("\n▶️ Analiz başladı... (Çıkmak için 'Q' tuşuna basın)")
        print("="*60)
        
        # Görselleştirme penceresi
        window_name = "⚽ AI Futbol Analizi - 'Q' ile Çık"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)
        
        # İşleme döngüsü
        while cap.isOpened():
            ret, frame = cap.read()
            
            if not ret:
                print("\n📹 Video sona erdi!")
                break
            
            self.frame_count += 1
            
            # Her 10. frame'i göster (performans için)
            if self.frame_count % 5 == 0:
                # Frame'i işle
                processed_frame = self.process_frame(frame)
                
                # Skor tabelası ekle
                processed_frame = self.draw_scoreboard(processed_frame)
                
                # Göster
                cv2.imshow(window_name, processed_frame)
                
                # Klavye kontrolü
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == ord('Q') or key == 27:  # Q veya ESC
                    print("\n⏹️ Kullanıcı tarafından durduruldu")
                    break
        
        # Temizlik
        cap.release()
        cv2.destroyAllWindows()
        
        # Özet
        self.print_summary()
    
    def process_frame(self, frame):
        """Her kareyi işle"""
        try:
            # YOLO tespiti
            results = self.model(frame, verbose=False)[0]
            detections = sv.Detections.from_ultralytics(results)
            
            # ByteTrack ile takip
            if self.tracker and len(detections) > 0:
                detections = self.tracker.update_with_detections(detections)
            
            # Görselleştirme
            box_annotator = sv.BoxAnnotator(thickness=2, color=sv.Color.from_hex("#00FF00"))
            label_annotator = sv.LabelAnnotator(
                text_thickness=2, 
                text_scale=0.6,
                text_color=sv.Color.from_hex("#000000"),
                text_padding=5
            )
            
            # Etiketler
            labels = []
            for i, (bbox, class_id, tracker_id) in enumerate(zip(
                detections.xyxy,
                detections.class_id,
                detections.tracker_id if detections.tracker_id is not None else [None] * len(detections)
            )):
                class_name = self.model.names[class_id]
                track_id = f"#{tracker_id}" if tracker_id is not None else ""
                labels.append(f"{class_name} {track_id}")
                
                # Top tespiti - gol kontrolü
                if 'ball' in class_name.lower() or 'sports ball' in class_name.lower():
                    self.check_goal(bbox, frame)
            
            # Annotate
            annotated_frame = box_annotator.annotate(scene=frame.copy(), detections=detections)
            annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
            
            # Kale ROI çiz
            if self.goal_roi:
                x, y, w, h = self.goal_roi
                cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 255), 3)
                cv2.putText(annotated_frame, "KALE", (x, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            
            # Zaman bilgisi
            current_time = self.frame_count / self.fps
            time_str = str(timedelta(seconds=int(current_time)))
            
            cv2.putText(annotated_frame, f"Zaman: {time_str} | Kare: {self.frame_count}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            return annotated_frame
            
        except Exception as e:
            print(f"⚠️ Frame işleme sorunu: {str(e)}")
            return frame
    
    def check_goal(self, ball_bbox, frame):
        """Gol kontrolü"""
        if not self.goal_roi:
            return
        
        current_time = self.frame_count / self.fps
        if current_time - self.last_goal_time < self.goal_cooldown:
            return
        
        # Topun pozisyonu
        x1, y1, x2, y2 = ball_bbox
        ball_center_x = (x1 + x2) / 2
        ball_center_y = y2
        
        # Kale koordinatları
        gx, gy, gw, gh = self.goal_roi
        
        # Top kale içinde mi?
        if gx <= ball_center_x <= (gx + gw) and gy <= ball_center_y <= (gy + gh):
            self.last_goal_time = current_time
            self.team_a_score += 1
            
            time_str = str(timedelta(seconds=int(current_time)))
            goal_msg = f"⚽ GOL! - [{time_str}]"
            self.goals_log.append(goal_msg)
            
            print(goal_msg)
    
    def draw_scoreboard(self, frame):
        """Skor tabelası çiz"""
        h, w = frame.shape[:2]
        
        # Skor paneli
        panel_height = 120
        panel = np.zeros((panel_height, 300, 3), dtype=np.uint8)
        panel[:] = (26, 26, 26)  # Koyu gri
        
        # Çerçeve
        cv2.rectangle(panel, (0, 0), (299, panel_height-1), (68, 68, 68), 2)
        
        # Başlık
        cv2.putText(panel, "CANLI SKOR", (70, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 170, 255), 2)
        
        # Skor
        score_text = f"{self.team_a_score} - {self.team_b_score}"
        cv2.putText(panel, score_text, (80, 75),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 136), 3)
        
        # Takım isimleri
        cv2.putText(panel, "Takim A - Takim B", (40, 105),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (136, 136, 136), 1)
        
        # Sağ üst köşeye yerleştir
        frame[10:10+panel_height, w-310:w-10] = panel
        
        return frame
    
    def print_summary(self):
        """Analiz özeti"""
        print("\n" + "="*60)
        print("📊 ANALİZ ÖZETİ")
        print("="*60)
        print(f"⚽ Toplam Gol: {self.team_a_score}")
        print(f"📹 İşlenen Kare: {self.frame_count}")
        print(f"⏱️ Video Süresi: {str(timedelta(seconds=int(self.frame_count / self.fps)))}")
        
        if self.goals_log:
            print("\n🎯 GOL DETAYLARI:")
            for goal in self.goals_log:
                print(f"   {goal}")
        else:
            print("\n⚠️ Hiç gol tespit edilmedi")
        
        print("="*60)


def main():
    """Ana fonksiyon"""
    print("="*60)
    print("⚽ AI DESTEKLİ FUTBOL ANALİZ ARACI")
    print("="*60)
    print("OpenCV GUI Versiyonu - Tcl/Tk Gerekmiyor!")
    print()
    
    analyzer = FootballAnalyzer()
    
    # Model yükle
    print("🤖 Model Yükleme")
    print("-" * 60)
    model_input = input("Model yolu (.pt) - Boş bırakırsanız yolov8n kullanılır\n(Örnek: C:\\model.pt veya Enter): ").strip()
    
    if not analyzer.load_model(model_input if model_input else None):
        print("\n❌ Model yüklenmedi. Çıkılıyor...")
        return
    
    # Video seç
    print("\n📁 Video Seçimi")
    print("-" * 60)
    video_input = input("Video yolu veya Boş (dosya seçici kullanmak için) girin: ").strip()
    
    if video_input:
        if not analyzer.select_video_direct(video_input):
            return
    else:
        if not analyzer.select_video_interactive():
            return
    
    # Analizi başlat
    analyzer.process_video()
    
    print("\n✅ Uygulama kapatıldı. İyi günler!")


if __name__ == "__main__":
    main()
