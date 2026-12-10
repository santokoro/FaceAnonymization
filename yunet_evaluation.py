
import cv2
import csv
from pathlib import Path

from face_detector import FaceDetector


VIDEO_PATH = "videos/test_video.mp4"
NUMBER_OF_FRAMES = 100

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results" / "yunet_evaluation"

ORIGINAL_DIR = RESULTS_DIR / "original"
ANNOTATED_DIR = RESULTS_DIR / "annotated"


def select_frames(total_frames, number):
    """Равномерно выбирает кадры по всей продолжительности видео."""

    if total_frames <= 0:
        return []

    count = min(total_frames, number)

    if count == 1:
        return [0]

    indices = [
        round(i * (total_frames - 1) / (count - 1))
        for i in range(count)
    ]

    return sorted(set(indices))


def main():
    ORIGINAL_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)

    video_path = PROJECT_DIR / VIDEO_PATH

    if not video_path.exists():
        raise FileNotFoundError(
            f"Видео не найдено: {video_path}"
        )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Не удалось открыть видео.")

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if total_frames <= 0:
        cap.release()
        raise RuntimeError(
            "Не удалось определить количество кадров."
        )

    frame_indices = select_frames(
        total_frames,
        NUMBER_OF_FRAMES
    )

    detector = FaceDetector()

    frame_results = []
    detection_results = []

    print("Начинаем оценку YuNet...")
    print(f"Всего кадров в видео: {total_frames}")
    print(f"Выбрано кадров: {len(frame_indices)}")

    for number, frame_index in enumerate(frame_indices, start=1):

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

        ret, frame = cap.read()

        if not ret:
            print(
                f"Не удалось прочитать кадр {frame_index}"
            )
            continue

        timestamp = frame_index / fps if fps > 0 else 0

        original_path = ORIGINAL_DIR / f"frame_{frame_index:06d}.jpg"

        cv2.imwrite(str(original_path), frame)

        detected_faces = detector.detect(frame)

        annotated = frame.copy()

        detector.draw_detections(
            annotated,
            detected_faces
        )

        annotated_path = (
            ANNOTATED_DIR / f"frame_{frame_index:06d}.jpg"
        )

        cv2.imwrite(str(annotated_path), annotated)

        frame_results.append({
            "frame_index": frame_index,
            "timestamp_seconds": round(timestamp, 3),
            "detections_count": len(detected_faces),
            "original_path": str(original_path.relative_to(PROJECT_DIR)),
            "annotated_path": str(annotated_path.relative_to(PROJECT_DIR))
        })

        for face_number, face in enumerate(detected_faces, start=1):

            x, y, w, h = face["box"]

            detection_results.append({
                "frame_index": frame_index,
                "face_number": face_number,
                "x": x,
                "y": y,
                "width": w,
                "height": h,
                "confidence": round(face["confidence"], 5)
            })

        print(
            f"[{number}/{len(frame_indices)}] "
            f"Кадр {frame_index}: "
            f"обнаружено лиц — {len(detected_faces)}"
        )

    cap.release()

    frame_csv = RESULTS_DIR / "frame_results.csv"

    with open(
        frame_csv,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "frame_index",
                "timestamp_seconds",
                "detections_count",
                "original_path",
                "annotated_path"
            ]
        )

        writer.writeheader()
        writer.writerows(frame_results)

    detection_csv = RESULTS_DIR / "detections.csv"

    with open(
        detection_csv,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "frame_index",
                "face_number",
                "x",
                "y",
                "width",
                "height",
                "confidence"
            ]
        )

        writer.writeheader()
        writer.writerows(detection_results)

    total_detections = sum(
        item["detections_count"]
        for item in frame_results
    )

    average_detections = (
        total_detections / len(frame_results)
        if frame_results else 0
    )

    print("\nОценка завершена.")
    print(f"Обработано кадров: {len(frame_results)}")
    print(f"Всего обнаружений: {total_detections}")
    print(
        f"Среднее число обнаружений на кадр: "
        f"{average_detections:.2f}"
    )

    print(f"\nРезультаты сохранены в: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
