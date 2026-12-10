
import cv2
import csv
import numpy as np

from pathlib import Path

from face_detector import FaceDetector
from anonymizer import FaceAnonymizer

BLUR_STRENGTH = 41
PIXELATION_STRENGTH = 15

FRAME_STEP = 10

METHODS = [
    ("blur", BLUR_STRENGTH),
    ("pixelation", PIXELATION_STRENGTH)
]

def calculate_sharpness(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    return cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()


def calculate_difference(original, processed):

    difference = cv2.absdiff(
        original,
        processed
    )

    return float(np.mean(difference))


def get_valid_box(box, width, height):

    x, y, w, h = map(int, box[:4])

    x1 = max(0, x)
    y1 = max(0, y)

    x2 = min(width, x + w)
    y2 = min(height, y + h)

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2

def process_frame(frame, faces, method, strength, anonymizer):

    result = frame.copy()

    for face in faces:

        box = face["box"]

        if method == "blur":

            anonymizer.apply_blur(
                result,
                box,
                strength
            )

        elif method == "pixelation":

            anonymizer.apply_pixelation(
                result,
                box,
                strength
            )

    return result

def run_quality_experiment(video_path, results_dir):

    detector = FaceDetector()
    anonymizer = FaceAnonymizer()

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Не удалось открыть видео!")

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    statistics = {
        method: {
            "faces": 0,
            "sharpness_before": [],
            "sharpness_after": [],
            "difference_inside": [],
            "difference_outside": []
        }
        for method, _ in METHODS
    }

    comparison_saved = False

    frame_number = 0

    print("Начало оценки качества анонимизации")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1

        if frame_number % FRAME_STEP != 0:
            continue

        height, width = frame.shape[:2]

        faces = detector.detect(frame)

        if not faces:
            continue

        valid_boxes = []

        for face in faces:

            box = get_valid_box(
                face["box"],
                width,
                height
            )

            if box is not None:
                valid_boxes.append(box)

        if not valid_boxes:
            continue

        face_mask = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        for x1, y1, x2, y2 in valid_boxes:
            w = x2 - x1
            h = y2 - y1

            padding_x = int(w * 0.15)
            padding_y = int(h * 0.20)

            expanded_x1 = max(0, x1 - padding_x)
            expanded_y1 = max(0, y1 - padding_y)

            expanded_x2 = min(width, x2 + padding_x)
            expanded_y2 = min(height, y2 + padding_y)

            face_mask[
                expanded_y1:expanded_y2,
                expanded_x1:expanded_x2
            ] = 255

        processed_frames = {}

        for method, strength in METHODS:

            processed = process_frame(
                frame,
                faces,
                method,
                strength,
                anonymizer
            )

            processed_frames[method] = processed

            data = statistics[method]

            data["faces"] += len(valid_boxes)

            for x1, y1, x2, y2 in valid_boxes:

                original_roi = frame[y1:y2, x1:x2]

                processed_roi = processed[y1:y2, x1:x2]

                sharpness_before = calculate_sharpness(
                    original_roi
                )

                sharpness_after = calculate_sharpness(
                    processed_roi
                )

                difference = calculate_difference(
                    original_roi,
                    processed_roi
                )

                data["sharpness_before"].append(
                    sharpness_before
                )

                data["sharpness_after"].append(
                    sharpness_after
                )

                data["difference_inside"].append(
                    difference
                )

            outside_mask = face_mask == 0

            if np.any(outside_mask):

                outside_original = frame[outside_mask]

                outside_processed = processed[outside_mask]

                outside_difference = np.mean(
                    np.abs(
                        outside_original.astype(np.float32)
                        - outside_processed.astype(np.float32)
                    )
                )

                data["difference_outside"].append(
                    float(outside_difference)
                )

        if not comparison_saved:

            comparison = np.hstack([
                frame,
                processed_frames["blur"],
                processed_frames["pixelation"]
            ])

            cv2.imwrite(
                str(results_dir / "quality_comparison.jpg"),
                comparison
            )

            comparison_saved = True

        if frame_number % 100 == 0:

            print(
                f"Проверено кадров: {frame_number}/{total_frames}"
            )

    cap.release()

    output_rows = []

    for method, strength in METHODS:

        data = statistics[method]

        before = data["sharpness_before"]
        after = data["sharpness_after"]

        avg_before = (
            float(np.mean(before)) if before else 0
        )

        avg_after = (
            float(np.mean(after)) if after else 0
        )

        reduction = (
            (avg_before - avg_after) / avg_before * 100
            if avg_before > 0 else 0
        )

        avg_inside = (
            float(np.mean(data["difference_inside"]))
            if data["difference_inside"] else 0
        )

        avg_outside = (
            float(np.mean(data["difference_outside"]))
            if data["difference_outside"] else 0
        )

        row = {
            "method": method,
            "strength": strength,
            "faces": data["faces"],
            "sharpness_before": avg_before,
            "sharpness_after": avg_after,
            "sharpness_reduction_percent": reduction,
            "difference_inside": avg_inside,
            "difference_outside": avg_outside
        }

        output_rows.append(row)

    csv_path = results_dir / "quality_results.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(output_rows[0].keys()),
            delimiter=";"
        )

        writer.writeheader()
        writer.writerows(output_rows)

    print("\n" + "=" * 55)
    print("РЕЗУЛЬТАТЫ ОЦЕНКИ КАЧЕСТВА")
    print("=" * 55)

    for row in output_rows:

        print("\nМетод:", row["method"])

        print(
            "Количество обработанных областей:",
            row["faces"]
        )

        print(
            f"Резкость до обработки: "
            f"{row['sharpness_before']:.2f}"
        )

        print(
            f"Резкость после обработки: "
            f"{row['sharpness_after']:.2f}"
        )

        print(
            f"Снижение резкости: "
            f"{row['sharpness_reduction_percent']:.2f}%"
        )

        print(
            f"Изменение внутри лица: "
            f"{row['difference_inside']:.2f}"
        )

        print(
            f"Изменение вне лица: "
            f"{row['difference_outside']:.4f}"
        )

    print("\nТаблица сохранена:", csv_path)

    if comparison_saved:
        print(
            "Сравнение изображений сохранено:",
            results_dir / "quality_comparison.jpg"
        )

def main():

    project_dir = Path(__file__).resolve().parent

    video_path = (
        project_dir / "videos" / "test_video.mp4"
    )

    results_dir = project_dir / "results"

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if not video_path.exists():

        print("Исходное видео не найдено!")
        return

    run_quality_experiment(
        video_path,
        results_dir
    )

    print("\nЭКСПЕРИМЕНТ ЗАВЕРШЁН!")


if __name__ == "__main__":
    main()
