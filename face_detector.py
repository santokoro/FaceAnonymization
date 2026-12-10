from pathlib import Path
import cv2


class FaceDetector:
    def __init__(
        self,
        model_path="models/face_detection_yunet_2023mar.onnx",
        score_threshold=0.8,
        nms_threshold=0.3,
        top_k=5000
    ):
        # Получаем путь к модели
        project_dir = Path(__file__).resolve().parent
        self.model_path = project_dir / model_path

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Модель не найдена: {self.model_path}"
            )

        # Создаём детектор лиц YuNet
        self.detector = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            (320, 320),
            score_threshold,
            nms_threshold,
            top_k
        )

        self.input_size = None

    def detect(self, frame):
        """
        Обнаруживает лица на одном видеокадре.

        Возвращает список обнаруженных лиц.
        """

        height, width = frame.shape[:2]

        # Обновляем размер входного изображения
        if self.input_size != (width, height):
            self.detector.setInputSize((width, height))
            self.input_size = (width, height)

        # Запускаем обнаружение
        _, faces = self.detector.detect(frame)

        detected_faces = []

        if faces is None:
            return detected_faces

        for face in faces:
            x, y, w, h = face[:4]

            detected_faces.append({
                "box": (
                    int(x),
                    int(y),
                    int(w),
                    int(h)
                ),
                "confidence": float(face[14]),
                "landmarks": face[4:14].reshape(5, 2)
            })

        return detected_faces

    @staticmethod
    def draw_detections(frame, detected_faces):
        """
        Отображает прямоугольники вокруг обнаруженных лиц.
        """

        for face in detected_faces:
            x, y, w, h = face["box"]
            confidence = face["confidence"]

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Face: {confidence:.2f}",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        return frame