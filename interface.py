
import cv2
import time

from pathlib import Path

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QFileDialog,
    QVBoxLayout,
    QHBoxLayout,
    QComboBox,
    QProgressBar,
    QGroupBox,
    QSlider,
    QMessageBox
)

from face_detector import FaceDetector
from anonymizer import FaceAnonymizer


class VideoWorker(QThread):

    frame_ready = pyqtSignal(QImage)
    progress_changed = pyqtSignal(int)
    stats_changed = pyqtSignal(int, float)
    finished_processing = pyqtSignal(str)
    error_occurred = pyqtSignal(str)

    def __init__(self, input_path, output_path, method, strength):
        super().__init__()

        self.input_path = input_path
        self.output_path = output_path
        self.method = method
        self.strength = strength

    def run(self):

        cap = None
        writer = None

        try:
            detector = FaceDetector()
            anonymizer = FaceAnonymizer()

            cap = cv2.VideoCapture(self.input_path)

            if not cap.isOpened():
                raise RuntimeError("Не удалось открыть видео.")

            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if fps <= 0:
                fps = 25.0

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            writer = cv2.VideoWriter(
                self.output_path,
                fourcc,
                fps,
                (width, height)
            )

            if not writer.isOpened():
                raise RuntimeError("Не удалось создать выходное видео.")

            frame_number = 0
            start_time = time.perf_counter()

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                faces = detector.detect(frame)

                # Применяем выбранную анонимизацию
                for face in faces:

                    box = face["box"]

                    if self.method == "blur":
                        anonymizer.apply_blur(
                            frame,
                            box,
                            self.strength
                        )

                    elif self.method == "pixelation":
                        anonymizer.apply_pixelation(
                            frame,
                            box,
                            self.strength
                        )

                writer.write(frame)

                frame_number += 1

                # Расчёт текущего FPS
                elapsed = time.perf_counter() - start_time
                current_fps = frame_number / elapsed if elapsed > 0 else 0

                self.stats_changed.emit(
                    len(faces),
                    current_fps
                )

                # Преобразование кадра для PyQt5
                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                image = QImage(
                    rgb.data,
                    rgb.shape[1],
                    rgb.shape[0],
                    rgb.strides[0],
                    QImage.Format_RGB888
                ).copy()

                self.frame_ready.emit(image)

                if total_frames > 0:
                    progress = int(
                        frame_number / total_frames * 100
                    )
                    self.progress_changed.emit(
                        min(progress, 100)
                    )

            self.finished_processing.emit(
                self.output_path
            )

        except Exception as error:
            self.error_occurred.emit(str(error))

        finally:
            if cap is not None:
                cap.release()

            if writer is not None:
                writer.release()


class FaceAnonymizationApp(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle(
            "Face Anonymization - Анонимизация лиц"
        )

        self.setMinimumSize(1000, 650)

        self.input_path = ""
        self.output_path = ""
        self.worker = None
        self.preview_cap = None

        self.setStyleSheet("""
            QMainWindow {
                background-color: #171923;
            }

            QWidget {
                color: white;
                font-size: 13px;
            }

            QGroupBox {
                border: 1px solid #3b4252;
                border-radius: 8px;
                margin-top: 12px;
                padding: 12px;
                font-weight: bold;
            }

            QPushButton {
                background-color: #3b82f6;
                border: none;
                border-radius: 6px;
                padding: 10px;
                color: white;
            }

            QPushButton:hover {
                background-color: #2563eb;
            }

            QPushButton:disabled {
                background-color: #4b5563;
                color: #b0b0b0;
            }

            QComboBox {
                background-color: #292f40;
                border: 1px solid #4b5563;
                border-radius: 5px;
                padding: 7px;
            }

            QProgressBar {
                border: 1px solid #4b5563;
                border-radius: 5px;
                text-align: center;
                background-color: #292f40;
            }

            QProgressBar::chunk {
                background-color: #22c55e;
                border-radius: 5px;
            }

            QSlider::groove:horizontal {
                background: #4b5563;
                height: 5px;
            }

            QSlider::handle:horizontal {
                background: #3b82f6;
                width: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }
        """)

        self.create_interface()

    def create_interface(self):

        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)

        title = QLabel("FACE ANONYMIZATION")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(
            "font-size: 25px; font-weight: bold; color: #60a5fa;"
        )

        subtitle = QLabel(
            "Система автоматической анонимизации лиц в видео"
        )
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet("color: #9ca3af;")

        main_layout.addWidget(title)
        main_layout.addWidget(subtitle)

        content_layout = QHBoxLayout()

        # Левая часть — видео
        video_group = QGroupBox("Предпросмотр видео")
        video_layout = QVBoxLayout(video_group)

        self.video_label = QLabel(
            "Выберите видеофайл для начала работы"
        )

        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(600, 400)
        self.video_label.setStyleSheet(
            "background-color: #0b0e16; "
            "border-radius: 8px; "
            "color: #9ca3af;"
        )

        video_layout.addWidget(self.video_label)

        self.progress = QProgressBar()
        self.progress.setValue(0)

        video_layout.addWidget(self.progress)

        content_layout.addWidget(video_group, 3)

        # Правая часть — настройки
        settings_group = QGroupBox("Настройки")
        settings_layout = QVBoxLayout(settings_group)

        self.open_button = QPushButton("Открыть видео")
        self.open_button.clicked.connect(
            self.open_video
        )

        settings_layout.addWidget(self.open_button)

        settings_layout.addWidget(
            QLabel("Метод анонимизации:")
        )

        self.method_combo = QComboBox()
        self.method_combo.addItem(
            "Gaussian Blur",
            "blur"
        )
        self.method_combo.addItem(
            "Pixelation",
            "pixelation"
        )

        settings_layout.addWidget(self.method_combo)

        settings_layout.addWidget(
            QLabel("Интенсивность эффекта:")
        )

        self.strength_slider = QSlider(
            Qt.Horizontal
        )
        self.strength_slider.setRange(3, 51)
        self.strength_slider.setValue(31)
        self.strength_slider.setSingleStep(2)

        self.strength_label = QLabel("31")

        self.strength_slider.valueChanged.connect(
            lambda value: self.strength_label.setText(
                str(value)
            )
        )

        settings_layout.addWidget(
            self.strength_slider
        )
        settings_layout.addWidget(
            self.strength_label
        )

        self.start_button = QPushButton(
            "Начать обработку"
        )
        self.start_button.clicked.connect(
            self.start_processing
        )

        settings_layout.addWidget(
            self.start_button
        )

        self.stats_label = QLabel(
            "Обнаружено лиц: 0\nFPS: 0"
        )

        self.stats_label.setStyleSheet(
            "font-size: 15px; color: #4ade80;"
        )

        settings_layout.addWidget(
            self.stats_label
        )

        settings_layout.addStretch()

        content_layout.addWidget(
            settings_group,
            1
        )

        main_layout.addLayout(content_layout)

        self.status_label = QLabel(
            "Ожидание выбора видео"
        )

        self.status_label.setStyleSheet(
            "color: #9ca3af; padding: 5px;"
        )

        main_layout.addWidget(self.status_label)

    def open_video(self):

        if self.worker is not None and self.worker.isRunning():
            return

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите видео",
            "",
            "Видео (*.mp4 *.avi *.mov *.mkv)"
        )

        if not path:
            return

        self.input_path = path

        # Показываем первый кадр видео
        if self.preview_cap is not None:
            self.preview_cap.release()

        self.preview_cap = cv2.VideoCapture(path)

        ret, frame = self.preview_cap.read()

        if ret:
            self.show_frame(frame)

        self.status_label.setText(
            f"Выбрано видео: {Path(path).name}"
        )

        self.progress.setValue(0)

    def show_frame(self, frame):

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = QImage(
            rgb.data,
            rgb.shape[1],
            rgb.shape[0],
            rgb.strides[0],
            QImage.Format_RGB888
        ).copy()

        self.show_qimage(image)

    def show_qimage(self, image):

        pixmap = QPixmap.fromImage(image)

        self.video_label.setPixmap(
            pixmap.scaled(
                self.video_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )

    def start_processing(self):

        if not self.input_path:
            QMessageBox.warning(
                self,
                "Внимание",
                "Сначала выберите видеофайл!"
            )
            return

        output_path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить результат",
            "anonymized_video.mp4",
            "MP4 Video (*.mp4)"
        )

        if not output_path:
            return

        if not output_path.lower().endswith(".mp4"):
            output_path += ".mp4"

        self.output_path = output_path

        method = self.method_combo.currentData()
        strength = self.strength_slider.value()

        if method == "blur" and strength % 2 == 0:
            strength += 1

        self.progress.setValue(0)
        self.start_button.setEnabled(False)
        self.open_button.setEnabled(False)

        self.status_label.setText(
            "Выполняется анонимизация..."
        )

        self.worker = VideoWorker(
            self.input_path,
            self.output_path,
            method,
            strength
        )

        self.worker.frame_ready.connect(
            self.show_qimage
        )

        self.worker.progress_changed.connect(
            self.progress.setValue
        )

        self.worker.stats_changed.connect(
            self.update_stats
        )

        self.worker.finished_processing.connect(
            self.processing_finished
        )

        self.worker.error_occurred.connect(
            self.processing_error
        )

        self.worker.start()

    def update_stats(self, faces, fps):

        self.stats_label.setText(
            f"Обнаружено лиц: {faces}\n"
            f"FPS: {fps:.2f}"
        )

    def processing_finished(self, path):

        self.progress.setValue(100)

        self.status_label.setText(
            "Обработка успешно завершена!"
        )

        self.start_button.setEnabled(True)
        self.open_button.setEnabled(True)

        QMessageBox.information(
            self,
            "Готово",
            f"Видео сохранено:\n{path}"
        )

    def processing_error(self, message):

        self.status_label.setText(
            "Ошибка обработки"
        )

        self.start_button.setEnabled(True)
        self.open_button.setEnabled(True)

        QMessageBox.critical(
            self,
            "Ошибка",
            message
        )

    def closeEvent(self, event):

        if self.worker is not None and self.worker.isRunning():
            QMessageBox.warning(
                self,
                "Обработка выполняется",
                "Дождитесь завершения обработки видео."
            )
            event.ignore()
            return

        if self.preview_cap is not None:
            self.preview_cap.release()

        event.accept()


def main():

    app = QApplication([])

    window = FaceAnonymizationApp()
    window.show()

    app.exec_()


if __name__ == "__main__":
    main()
