
import cv2


class FaceAnonymizer:

    @staticmethod
    def apply_blur(frame, box, strength=51):
        """
        Анонимизация лица с помощью Gaussian Blur.
        """

        x, y, w, h = box
        height, width = frame.shape[:2]

        # Немного расширяем область лица
        padding_x = int(w * 0.15)
        padding_y = int(h * 0.20)

        x1 = max(0, x - padding_x)
        y1 = max(0, y - padding_y)
        x2 = min(width, x + w + padding_x)
        y2 = min(height, y + h + padding_y)

        roi = frame[y1:y2, x1:x2]

        if roi.size == 0:
            return

        # Размер ядра должен быть нечётным
        kernel = max(3, strength)
        if kernel % 2 == 0:
            kernel += 1

        blurred = cv2.GaussianBlur(
            roi,
            (kernel, kernel),
            0
        )

        frame[y1:y2, x1:x2] = blurred

    @staticmethod
    def apply_pixelation(frame, box, pixel_size=12):
        """
        Анонимизация лица с помощью пикселизации.
        """

        x, y, w, h = box
        height, width = frame.shape[:2]

        padding_x = int(w * 0.15)
        padding_y = int(h * 0.20)

        x1 = max(0, x - padding_x)
        y1 = max(0, y - padding_y)
        x2 = min(width, x + w + padding_x)
        y2 = min(height, y + h + padding_y)

        roi = frame[y1:y2, x1:x2]

        if roi.size == 0:
            return

        roi_height, roi_width = roi.shape[:2]

        # Уменьшаем изображение
        small = cv2.resize(
            roi,
            (
                max(1, roi_width // pixel_size),
                max(1, roi_height // pixel_size)
            ),
            interpolation=cv2.INTER_LINEAR
        )

        # Увеличиваем обратно с эффектом мозаики
        pixelated = cv2.resize(
            small,
            (roi_width, roi_height),
            interpolation=cv2.INTER_NEAREST
        )

        frame[y1:y2, x1:x2] = pixelated

    def anonymize(self, frame, detected_faces, method="blur"):
        """
        Применяет выбранный метод ко всем обнаруженным лицам.
        """

        for face in detected_faces:
            box = face["box"]

            if method == "blur":
                self.apply_blur(frame, box)

            elif method == "pixelation":
                self.apply_pixelation(frame, box)

        return frame
