
import sys
import csv
import json
from pathlib import Path

import cv2

from PyQt5.QtCore import Qt, QRect, QPoint, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QHBoxLayout,
    QGroupBox,
    QMessageBox,
    QProgressBar
)


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results" / "yunet_evaluation"

ANNOTATIONS_FILE = RESULTS_DIR / "annotations.json"


class ImageCanvas(QWidget):
    """Отображает кадр, обнаружения и позволяет рисовать пропущенные лица."""

    missed_box_added = pyqtSignal(tuple)

    def __init__(self):
        super().__init__()

        self.setMinimumSize(850, 550)

        self.image = None
        self.detections = []
        self.missed_boxes = []

        self.drawing = False
        self.start_point = None
        self.current_point = None

    def set_data(self, image, detections, missed_boxes):
        self.image = image
        self.detections = detections
        self.missed_boxes = missed_boxes
        self.drawing = False
        self.update()

    def image_rect(self):
        if self.image is None:
            return QRect()

        h, w = self.image.shape[:2]

        scale = min(
            self.width() / w,
            self.height() / h
        )

        display_w = int(w * scale)
        display_h = int(h * scale)

        x = (self.width() - display_w) // 2
        y = (self.height() - display_h) // 2

        return QRect(x, y, display_w, display_h)

    def widget_to_image(self, point):
        rect = self.image_rect()

        if not rect.contains(point):
            return None

        h, w = self.image.shape[:2]

        x = int((point.x() - rect.x()) * w / rect.width())
        y = int((point.y() - rect.y()) * h / rect.height())

        x = max(0, min(w - 1, x))
        y = max(0, min(h - 1, y))

        return x, y

    def paintEvent(self, event):
        painter = QPainter(self)

        painter.fillRect(self.rect(), Qt.black)

        if self.image is None:
            painter.setPen(Qt.white)
            painter.drawText(
                self.rect(),
                Qt.AlignCenter,
                "Изображение не загружено"
            )
            return

        rgb = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        qimage = QImage(
            rgb.data,
            w,
            h,
            3 * w,
            QImage.Format_RGB888
        ).copy()

        pixmap = QPixmap.fromImage(qimage)

        rect = self.image_rect()

        painter.drawPixmap(rect, pixmap)

        scale_x = rect.width() / w
        scale_y = rect.height() / h

        painter.setPen(QPen(Qt.green, 2))

        for index, detection in enumerate(self.detections):
            if detection.get("is_false", False):
                continue

            x = detection["x"]
            y = detection["y"]
            bw = detection["width"]
            bh = detection["height"]

            box = QRect(
                rect.x() + int(x * scale_x),
                rect.y() + int(y * scale_y),
                int(bw * scale_x),
                int(bh * scale_y)
            )

            painter.drawRect(box)
            painter.drawText(
                box.topLeft() + QPoint(0, -5),
                f"YuNet {index + 1}"
            )

        painter.setPen(QPen(Qt.red, 3))

        for index, box_data in enumerate(self.missed_boxes):
            x, y, bw, bh = box_data

            box = QRect(
                rect.x() + int(x * scale_x),
                rect.y() + int(y * scale_y),
                int(bw * scale_x),
                int(bh * scale_y)
            )

            painter.drawRect(box)
            painter.drawText(
                box.topLeft() + QPoint(0, -5),
                f"Пропуск {index + 1}"
            )

        if self.drawing and self.start_point and self.current_point:
            painter.setPen(QPen(Qt.yellow, 2, Qt.DashLine))

            x1, y1 = self.start_point
            x2, y2 = self.current_point

            temporary_box = QRect(
                rect.x() + int(min(x1, x2) * scale_x),
                rect.y() + int(min(y1, y2) * scale_y),
                int(abs(x2 - x1) * scale_x),
                int(abs(y2 - y1) * scale_y)
            )

            painter.drawRect(temporary_box)

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton or self.image is None:
            return

        point = self.widget_to_image(event.pos())

        if point is None:
            return

        self.start_point = point
        self.current_point = point
        self.drawing = True
        self.update()

    def mouseMoveEvent(self, event):
        if not self.drawing:
            return

        point = self.widget_to_image(event.pos())

        if point is not None:
            self.current_point = point
            self.update()

    def mouseReleaseEvent(self, event):
        if not self.drawing:
            return

        point = self.widget_to_image(event.pos())

        self.drawing = False

        if point is None:
            self.update()
            return

        x1, y1 = self.start_point
        x2, y2 = point

        x = min(x1, x2)
        y = min(y1, y2)
        w = abs(x2 - x1)
        h = abs(y2 - y1)

        if w >= 5 and h >= 5:
            self.missed_box_added.emit((x, y, w, h))

        self.start_point = None
        self.current_point = None
        self.update()


class AnnotationTool(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("YuNet — проверка обнаружений")
        self.resize(1250, 850)

        self.frames = []
        self.detections = {}

        self.annotations = {}
        self.current_index = 0

        self.load_data()
        self.load_annotations()
        self.create_interface()

        if self.frames:
            self.show_frame(0)

    def load_data(self):
        frame_csv = RESULTS_DIR / "frame_results.csv"
        detection_csv = RESULTS_DIR / "detections.csv"

        if not frame_csv.exists() or not detection_csv.exists():
            raise FileNotFoundError(
                "Не найдены CSV-файлы. "
                "Сначала запустите yunet_evaluation.py"
            )

        with open(
            frame_csv,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:
            self.frames = list(csv.DictReader(file))

        with open(
            detection_csv,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:
            rows = list(csv.DictReader(file))

        for row in rows:
            frame_index = int(row["frame_index"])

            self.detections.setdefault(frame_index, []).append({
                "x": int(row["x"]),
                "y": int(row["y"]),
                "width": int(row["width"]),
                "height": int(row["height"]),
                "confidence": float(row["confidence"])
            })

        self.frames.sort(
            key=lambda item: int(item["frame_index"])
        )

    def load_annotations(self):
        if ANNOTATIONS_FILE.exists():
            with open(
                ANNOTATIONS_FILE,
                "r",
                encoding="utf-8"
            ) as file:
                self.annotations = json.load(file)

    def create_interface(self):
        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)

        self.info_label = QLabel()
        self.info_label.setStyleSheet(
            "font-size: 16px; font-weight: bold;"
        )

        main_layout.addWidget(self.info_label)

        content_layout = QHBoxLayout()

        self.canvas = ImageCanvas()
        self.canvas.missed_box_added.connect(
            self.add_missed_box
        )

        content_layout.addWidget(self.canvas, stretch=4)

        side_layout = QVBoxLayout()

        detections_group = QGroupBox(
            "Обнаружения YuNet"
        )

        detections_layout = QVBoxLayout(detections_group)

        detections_layout.addWidget(
            QLabel(
                "Поставь галочку напротив ложного обнаружения."
            )
        )

        self.detection_list = QListWidget()
        self.detection_list.itemChanged.connect(
            self.update_detection_status
        )

        detections_layout.addWidget(self.detection_list)

        side_layout.addWidget(detections_group)

        missed_group = QGroupBox(
            "Пропущенные лица"
        )

        missed_layout = QVBoxLayout(missed_group)

        missed_layout.addWidget(
            QLabel(
                "Нарисуй рамку мышью на изображении."
            )
        )

        self.missed_list = QListWidget()
        missed_layout.addWidget(self.missed_list)

        self.remove_missed_button = QPushButton(
            "Удалить выбранную рамку"
        )
        self.remove_missed_button.clicked.connect(
            self.remove_missed_box
        )

        missed_layout.addWidget(self.remove_missed_button)

        side_layout.addWidget(missed_group)

        content_layout.addLayout(side_layout, stretch=1)

        main_layout.addLayout(content_layout)

        navigation = QHBoxLayout()

        self.previous_button = QPushButton("← Назад")
        self.previous_button.clicked.connect(
            self.previous_frame
        )

        self.next_button = QPushButton("Далее →")
        self.next_button.clicked.connect(
            self.next_frame
        )

        self.save_button = QPushButton("Сохранить разметку")
        self.save_button.clicked.connect(
            self.save_annotations
        )

        navigation.addWidget(self.previous_button)
        navigation.addWidget(self.next_button)
        navigation.addWidget(self.save_button)

        main_layout.addLayout(navigation)

        self.progress = QProgressBar()
        main_layout.addWidget(self.progress)

        self.statistics_label = QLabel()
        main_layout.addWidget(self.statistics_label)

        self.update_statistics()

    def current_frame_id(self):
        return str(
            int(self.frames[self.current_index]["frame_index"])
        )

    def get_current_annotation(self):
        frame_id = self.current_frame_id()

        if frame_id not in self.annotations:
            self.annotations[frame_id] = {
                "false_detections": [],
                "missed_boxes": []
            }

        return self.annotations[frame_id]

    def show_frame(self, index):
        if not self.frames:
            return

        self.current_index = index

        frame_info = self.frames[index]
        frame_id = str(int(frame_info["frame_index"]))

        original_path = (
            PROJECT_DIR / frame_info["original_path"]
        )

        image = cv2.imread(str(original_path))

        if image is None:
            QMessageBox.warning(
                self,
                "Ошибка",
                f"Не удалось открыть изображение:\n{original_path}"
            )
            return

        annotation = self.get_current_annotation()

        false_ids = set(
            annotation["false_detections"]
        )

        detections = self.detections.get(
            int(frame_id),
            []
        )

        self.detection_list.blockSignals(True)
        self.detection_list.clear()

        canvas_detections = []

        for detection_index, detection in enumerate(detections):
            is_false = detection_index in false_ids

            item = QListWidgetItem(
                f"Обнаружение {detection_index + 1} | "
                f"уверенность: {detection['confidence']:.3f}"
            )

            item.setFlags(
                item.flags() | Qt.ItemIsUserCheckable
            )

            item.setCheckState(
                Qt.Checked if is_false else Qt.Unchecked
            )

            item.setData(
                Qt.UserRole,
                detection_index
            )

            self.detection_list.addItem(item)

            canvas_detections.append({
                **detection,
                "is_false": is_false
            })

        self.detection_list.blockSignals(False)

        self.missed_list.clear()

        for missed_index, box in enumerate(
            annotation["missed_boxes"]
        ):
            self.missed_list.addItem(
                f"Пропущенное лицо {missed_index + 1}: {box}"
            )

        self.canvas.set_data(
            image,
            canvas_detections,
            annotation["missed_boxes"]
        )

        self.info_label.setText(
            f"Кадр {index + 1} из {len(self.frames)} "
            f"| Номер кадра в видео: {frame_id} "
            f"| Обнаружено лиц: {len(detections)}"
        )

        self.progress.setValue(
            int((index + 1) / len(self.frames) * 100)
        )

        self.previous_button.setEnabled(index > 0)
        self.next_button.setEnabled(
            index < len(self.frames) - 1
        )

        self.update_statistics()

    def update_detection_status(self, item):
        frame_id = self.current_frame_id()
        annotation = self.get_current_annotation()

        detection_index = item.data(Qt.UserRole)

        false_ids = set(
            annotation["false_detections"]
        )

        if item.checkState() == Qt.Checked:
            false_ids.add(detection_index)
        else:
            false_ids.discard(detection_index)

        annotation["false_detections"] = sorted(false_ids)

        self.refresh_canvas()
        self.update_statistics()

    def refresh_canvas(self):
        frame_id = int(
            self.frames[self.current_index]["frame_index"]
        )

        annotation = self.get_current_annotation()

        false_ids = set(
            annotation["false_detections"]
        )

        canvas_detections = []

        for index, detection in enumerate(
            self.detections.get(frame_id, [])
        ):
            canvas_detections.append({
                **detection,
                "is_false": index in false_ids
            })

        image_path = (
            PROJECT_DIR /
            self.frames[self.current_index]["original_path"]
        )

        image = cv2.imread(str(image_path))

        self.canvas.set_data(
            image,
            canvas_detections,
            annotation["missed_boxes"]
        )

    def add_missed_box(self, box):
        annotation = self.get_current_annotation()

        annotation["missed_boxes"].append(
            list(box)
        )

        self.missed_list.addItem(
            f"Пропущенное лицо "
            f"{len(annotation['missed_boxes'])}: {box}"
        )

        self.refresh_canvas()
        self.update_statistics()

    def remove_missed_box(self):
        selected = self.missed_list.currentRow()

        if selected < 0:
            return

        annotation = self.get_current_annotation()

        if selected < len(annotation["missed_boxes"]):
            annotation["missed_boxes"].pop(selected)

        self.show_frame(self.current_index)

    def previous_frame(self):
        self.save_annotations()

        if self.current_index > 0:
            self.show_frame(self.current_index - 1)

    def next_frame(self):
        self.save_annotations()

        if self.current_index < len(self.frames) - 1:
            self.show_frame(self.current_index + 1)

    def update_statistics(self):
        total = sum(
            len(items)
            for items in self.detections.values()
        )

        false_positive = sum(
            len(item.get("false_detections", []))
            for item in self.annotations.values()
        )

        false_negative = sum(
            len(item.get("missed_boxes", []))
            for item in self.annotations.values()
        )

        true_positive = total - false_positive

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive > 0 else 0
        )

        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative > 0 else 0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0
        )

        self.statistics_label.setText(
            f"Предварительная статистика: "
            f"TP = {true_positive} | "
            f"FP = {false_positive} | "
            f"FN = {false_negative} | "
            f"Precision = {precision:.4f} | "
            f"Recall = {recall:.4f} | "
            f"F1 = {f1:.4f}"
        )

    def save_annotations(self):
        RESULTS_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            ANNOTATIONS_FILE,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                self.annotations,
                file,
                ensure_ascii=False,
                indent=4
            )

        self.update_statistics()

    def closeEvent(self, event):
        self.save_annotations()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)

    try:
        window = AnnotationTool()
        window.show()
        sys.exit(app.exec_())

    except Exception as error:
        QMessageBox.critical(
            None,
            "Ошибка запуска",
            str(error)
        )
        sys.exit(1)
