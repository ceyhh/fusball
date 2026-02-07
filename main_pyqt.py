"""
AI Destekli Futbol Analiz Aracı - PyQt5 Versiyonu
Sabit kamera ile çekilmiş halı saha maçlarını analiz eden masaüstü uygulaması
"""

import sys
import cv2
import numpy as np
from datetime import timedelta
from pathlib import Path
import time
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QListWidget, QFileDialog, QMessageBox,
    QFrame, QSizePolicy
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont

try:
    from ultralytics import YOLO
    import supervision as sv
except ImportError:
    print("Gerekli kütüphaneler eksik!")
    print("Lütfen şu komutları çalıştırın:")
    print("pip install ultralytics supervision opencv-python")
    sys.exit(1)


class VideoProcessingThread(QThread):
    """Video İşleme Thread'i"""
    frame_processed = pyqtSignal(np.ndarray)
    goal_detected = pyqtSignal(str)
    video_ended = pyqtSignal()
    error_occurred = pyqtSignal(str)
    
    def __init__(self):
        super().__init__()
        self.video_path = None
        self.model = None
        self.is_running = False
        self.goal_roi = None
        self.last_goal_time = 0
        self.goal_cooldown = 5.0
        self.tracker = None
        self.frame_count = 0
        self.fps = 30
        
    def setup(self, video_path, model, goal_roi):
        """Thread'i hazırla"""
        self.video_path = video_path
        self.model = model
        self.goal_roi = goal_roi
        self.tracker = sv.ByteTrack()
        self.frame_count = 0
        
    def run(self):
        """Video işleme döngüsü"""
        try:
            cap = cv2.VideoCapture(self.video_path)
            
            if not cap.isOpened():
                self.error_occurred.emit("Video açılamadı!")
                return
            
            self.fps = int(cap.get(cv2.CAP_PROP_FPS))
            if self.fps == 0:
                self.fps = 30
            
            self.is_running = True
            
            while self.is_running and cap.isOpened():
                ret, frame = cap.read()
                
                if not ret:
                    self.video_ended.emit()
                    break
                
                self.frame_count += 1
                
                # Frame'i işle
                processed_frame = self.process_frame(frame)
                
                # Ana thread'e gönder
                self.frame_processed.emit(processed_frame)
                
                # FPS kontrolü
                time.sleep(1 / self.fps)
            
            cap.release()
            self.is_running = False
            
        except Exception as e:
            self.error_occurred.emit(f"Video işleme hatası: {str(e)}")
    
    def process_frame(self, frame):
        """Her kareyi işle"""
        try:
            # YOLO tespiti
            results = self.model(frame, verbose=False)[0]
            detections = sv.Detections.from_ultralytics(results)
            
            # ByteTrack ile takip
            if self.tracker:
                detections = self.tracker.update_with_detections(detections)
            
            # Görselleştirme
            box_annotator = sv.BoxAnnotator(thickness=2)
            label_annotator = sv.LabelAnnotator(text_thickness=2, text_scale=0.5)
            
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
                if 'ball' in class_name.lower() or 'top' in class_name.lower() or 'sports ball' in class_name.lower():
                    self.check_goal(bbox, frame)
            
            # Annotate
            annotated_frame = box_annotator.annotate(scene=frame.copy(), detections=detections)
            annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
            
            # Kale ROI
            if self.goal_roi:
                x, y, w, h = self.goal_roi
                cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 255), 3)
                cv2.putText(annotated_frame, "KALE", (x, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            
            # Zaman bilgisi
            current_time = self.frame_count / self.fps
            time_str = str(timedelta(seconds=int(current_time)))
            cv2.putText(annotated_frame, f"Time: {time_str} | Frame: {self.frame_count}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            return annotated_frame
            
        except Exception as e:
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
            time_str = str(timedelta(seconds=int(current_time)))
            self.goal_detected.emit(time_str)
            
            # GOL yazısı
            cv2.putText(frame, "*** GOL ***",
                       (int(frame.shape[1] / 2) - 150, int(frame.shape[0] / 2)),
                       cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 255, 0), 8)
    
    def stop(self):
        """Thread'i durdur"""
        self.is_running = False


class FootballAnalyzerApp(QMainWindow):
    """Ana Uygulama Sınıfı"""
    
    def __init__(self):
        super().__init__()
        self.video_path = None
        self.model_path = None
        self.model = None
        self.goal_roi = None
        self.team_a_score = 0
        self.team_b_score = 0
        self.video_thread = None
        
        self.init_ui()
        
    def init_ui(self):
        """UI Oluştur"""
        self.setWindowTitle("⚽ AI Destekli Futbol Analiz Aracı")
        self.setGeometry(100, 100, 1400, 800)
        self.setStyleSheet("background-color: #1a1a1a;")
        
        # Ana Widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        # ========== SOL PANEL ==========
        left_panel = self.create_left_panel()
        main_layout.addWidget(left_panel)
        
        # ========== ORTA PANEL ==========
        center_panel = self.create_center_panel()
        main_layout.addWidget(center_panel, stretch=1)
        
        # ========== SAĞ PANEL ==========
        right_panel = self.create_right_panel()
        main_layout.addWidget(right_panel)
        
        # Durum çubuğu
        self.statusBar().setStyleSheet("background-color: #333; color: #0f0;")
        self.statusBar().showMessage("✅ Hazır | Video ve model seçin, ardından analizi başlatın")
        
    def create_left_panel(self):
        """Sol kontrol paneli"""
        panel = QFrame()
        panel.setFixedWidth(300)
        panel.setStyleSheet("background-color: #2d2d2d; border-radius: 10px;")
        layout = QVBoxLayout(panel)
        layout.setSpacing(10)
        
        # Başlık
        title = QLabel("⚽ Futbol Analiz")
        title.setFont(QFont("Arial", 18, QFont.Bold))
        title.setStyleSheet("color: #00ff88; background-color: transparent;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        layout.addSpacing(20)
        
        # Video Yükle
        self.btn_load_video = QPushButton("📁 Video Yükle")
        self.btn_load_video.clicked.connect(self.load_video)
        self.btn_load_video.setStyleSheet(self.button_style("#0066cc"))
        layout.addWidget(self.btn_load_video)
        
        self.video_label = QLabel("Video seçilmedi")
        self.video_label.setStyleSheet("color: #888; background-color: transparent;")
        self.video_label.setWordWrap(True)
        self.video_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.video_label)
        
        # Model Seç
        self.btn_load_model = QPushButton("🤖 Model Seç (.pt)")
        self.btn_load_model.clicked.connect(self.load_model)
        self.btn_load_model.setStyleSheet(self.button_style("#8800cc"))
        layout.addWidget(self.btn_load_model)
        
        self.model_label = QLabel("Model seçilmedi (varsayılan: yolov8n)")
        self.model_label.setStyleSheet("color: #888; background-color: transparent;")
        self.model_label.setWordWrap(True)
        self.model_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.model_label)
        
        # Ayırıcı
        layout.addWidget(self.create_separator())
        
        # Başlat
        self.btn_start = QPushButton("▶️ Analizi Başlat")
        self.btn_start.clicked.connect(self.start_analysis)
        self.btn_start.setStyleSheet(self.button_style("#00cc44"))
        layout.addWidget(self.btn_start)
        
        # Durdur
        self.btn_stop = QPushButton("⏹️ Durdur")
        self.btn_stop.clicked.connect(self.stop_analysis)
        self.btn_stop.setStyleSheet(self.button_style("#cc0000"))
        self.btn_stop.setEnabled(False)
        layout.addWidget(self.btn_stop)
        
        # Ayırıcı
        layout.addWidget(self.create_separator())
        
        # Skor Tabelası
        score_frame = QFrame()
        score_frame.setStyleSheet("background-color: #1a1a1a; border: 2px solid #444; border-radius: 10px;")
        score_layout = QVBoxLayout(score_frame)
        
        score_title = QLabel("📊 CANLI SKOR")
        score_title.setFont(QFont("Arial", 14, QFont.Bold))
        score_title.setStyleSheet("color: #ffaa00; background-color: transparent;")
        score_title.setAlignment(Qt.AlignCenter)
        score_layout.addWidget(score_title)
        
        self.score_label = QLabel("0 - 0")
        self.score_label.setFont(QFont("Arial", 48, QFont.Bold))
        self.score_label.setStyleSheet("color: #00ff88; background-color: transparent;")
        self.score_label.setAlignment(Qt.AlignCenter)
        score_layout.addWidget(self.score_label)
        
        team_label = QLabel("Takım A  -  Takım B")
        team_label.setStyleSheet("color: #888; background-color: transparent;")
        team_label.setAlignment(Qt.AlignCenter)
        score_layout.addWidget(team_label)
        
        layout.addWidget(score_frame)
        layout.addStretch()
        
        return panel
    
    def create_center_panel(self):
        """Orta video paneli"""
        panel = QFrame()
        panel.setStyleSheet("background-color: #000; border-radius: 10px;")
        layout = QVBoxLayout(panel)
        
        title = QLabel("📹 Video Görüntüsü")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        title.setStyleSheet("color: #fff; background-color: transparent;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # Video Label
        self.video_display = QLabel()
        self.video_display.setStyleSheet("background-color: #000; border: 2px solid #444;")
        self.video_display.setAlignment(Qt.AlignCenter)
        self.video_display.setScaledContents(False)
        self.video_display.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video_display.setText("Video yüklendikten sonra buraya gelecek")
        layout.addWidget(self.video_display)
        
        return panel
    
    def create_right_panel(self):
        """Sağ log paneli"""
        panel = QFrame()
        panel.setFixedWidth(300)
        panel.setStyleSheet("background-color: #2d2d2d; border-radius: 10px;")
        layout = QVBoxLayout(panel)
        
        # Başlık
        title = QLabel("📝 GOL LOGları")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        title.setStyleSheet("color: #ffaa00; background-color: transparent;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        layout.addSpacing(10)
        
        # Log Liste
        self.log_list = QListWidget()
        self.log_list.setStyleSheet("""
            QListWidget {
                background-color: #1a1a1a;
                color: #00ff88;
                border: none;
                font-family: 'Consolas';
                font-size: 10pt;
            }
        """)
        layout.addWidget(self.log_list)
        
        # Temizle
        btn_clear = QPushButton("🗑️ Logları Temizle")
        btn_clear.clicked.connect(self.clear_log)
        btn_clear.setStyleSheet(self.button_style("#cc6600"))
        layout.addWidget(btn_clear)
        
        return panel
    
    def create_separator(self):
        """Ayırıcı çizgi"""
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("background-color: #444;")
        line.setFixedHeight(2)
        return line
    
    def button_style(self, color):
        """Buton stili"""
        return f"""
            QPushButton {{
                background-color: {color};
                color: white;
                border: none;
                padding: 10px;
                border-radius: 5px;
                font-size: 12pt;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: {color}dd;
            }}
            QPushButton:pressed {{
                background-color: {color}aa;
            }}
            QPushButton:disabled {{
                background-color: #555;
                color: #888;
            }}
        """
    
    def load_video(self):
        """Video yükle"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Video Dosyası Seç",
            "",
            "Video Dosyaları (*.mp4 *.avi *.mov *.mkv);;Tüm Dosyalar (*.*)"
        )
        
        if file_path:
            self.video_path = file_path
            filename = Path(file_path).name
            self.video_label.setText(f"✅ {filename}")
            self.statusBar().showMessage(f"Video yüklendi: {filename}")
    
    def load_model(self):
        """Model yükle"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "YOLO Model Dosyası Seç",
            "",
            "PyTorch Model (*.pt);;Tüm Dosyalar (*.*)"
        )
        
        if file_path:
            self.model_path = file_path
            filename = Path(file_path).name
            self.model_label.setText(f"✅ {filename}")
            self.statusBar().showMessage(f"Model yüklendi: {filename}")
    
    def start_analysis(self):
        """Analizi başlat"""
        if not self.video_path:
            QMessageBox.warning(self, "Uyarı", "Lütfen önce bir video dosyası seçin!")
            return
        
        # Model yükle
        try:
            if self.model_path:
                self.statusBar().showMessage("Model yükleniyor...")
                self.model = YOLO(self.model_path)
            else:
                self.statusBar().showMessage("Varsayılan YOLOv8n modeli yükleniyor...")
                self.model = YOLO("yolov8n.pt")
            
            self.statusBar().showMessage("✅ Model başarıyla yüklendi!")
            
        except Exception as e:
            QMessageBox.critical(self, "Hata", f"Model yüklenirken hata oluştu:\n{str(e)}")
            return
        
        # Kale tespiti
        cap = cv2.VideoCapture(self.video_path)
        ret, first_frame = cap.read()
        cap.release()
        
        if ret:
            self.goal_roi = self.auto_detect_goal(first_frame)
        
        if not self.goal_roi:
            QMessageBox.warning(self, "Uyarı", "Kale tespit edilemedi. Manuel seçim yapın.")
            self.goal_roi = cv2.selectROI("Kale Bölgesini Seçin", first_frame, fromCenter=False)
            cv2.destroyAllWindows()
        
        # Butonları güncelle
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_load_video.setEnabled(False)
        self.btn_load_model.setEnabled(False)
        
        # Skorları sıfırla
        self.team_a_score = 0
        self.team_b_score = 0
        self.update_score()
        
        # Video thread'ini başlat
        self.video_thread = VideoProcessingThread()
        self.video_thread.setup(self.video_path, self.model, self.goal_roi)
        self.video_thread.frame_processed.connect(self.display_frame)
        self.video_thread.goal_detected.connect(self.on_goal_detected)
        self.video_thread.video_ended.connect(self.on_video_ended)
        self.video_thread.error_occurred.connect(self.on_error)
        self.video_thread.start()
        
        self.statusBar().showMessage("🔴 Analiz başladı...")
    
    def stop_analysis(self):
        """Analizi durdur"""
        if self.video_thread:
            self.video_thread.stop()
            self.video_thread.wait()
        
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_load_video.setEnabled(True)
        self.btn_load_model.setEnabled(True)
        
        self.statusBar().showMessage("⏹️ Analiz durduruldu")
    
    def auto_detect_goal(self, frame):
        """Otomatik kale tespiti"""
        try:
            results = self.model(frame, verbose=False)[0]
            class_names = results.names
            
            goal_keywords = ['goal', 'goalpost', 'net', 'kale']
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
                        roi = (x1, y1, x2 - x1, y2 - y1)
                        self.add_log(f"✅ Kale otomatik tespit edildi")
                        return roi
            
            return None
            
        except Exception as e:
            return None
    
    def display_frame(self, frame):
        """Frame'i görüntüle"""
        try:
            # BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            
            # QImage oluştur
            qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
            
            # Pixmap'e çevir ve ölçeklendir
            pixmap = QPixmap.fromImage(qt_image)
            scaled_pixmap = pixmap.scaled(
                self.video_display.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            
            self.video_display.setPixmap(scaled_pixmap)
            
        except Exception as e:
            pass
    
    def on_goal_detected(self, time_str):
        """Gol tespit edildiğinde"""
        self.team_a_score += 1
        self.update_score()
        self.add_log(f"⚽ GOL! - [{time_str}]")
    
    def on_video_ended(self):
        """Video bittiğinde"""
        self.add_log("📹 Video sona erdi")
        self.stop_analysis()
    
    def on_error(self, error_msg):
        """Hata oluştuğunda"""
        QMessageBox.critical(self, "Hata", error_msg)
        self.stop_analysis()
    
    def update_score(self):
        """Skoru güncelle"""
        self.score_label.setText(f"{self.team_a_score} - {self.team_b_score}")
    
    def add_log(self, message):
        """Log ekle"""
        self.log_list.addItem(message)
        self.log_list.scrollToBottom()
    
    def clear_log(self):
        """Logları temizle"""
        self.log_list.clear()
    
    def closeEvent(self, event):
        """Pencere kapatılırken"""
        if self.video_thread and self.video_thread.isRunning():
            reply = QMessageBox.question(
                self,
                "Çıkış",
                "Analiz devam ediyor. Çıkmak istediğinizden emin misiniz?",
                QMessageBox.Yes | QMessageBox.No
            )
            
            if reply == QMessageBox.Yes:
                self.stop_analysis()
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()


def main():
    """Ana fonksiyon"""
    app = QApplication(sys.argv)
    window = FootballAnalyzerApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
