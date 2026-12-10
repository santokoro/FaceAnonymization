
import cv2
import csv
import time

from pathlib import Path

from face_detector import FaceDetector
from anonymizer import FaceAnonymizer


def run_experiment(video_path, method, strength):

    print("\n" + "=" * 45)
    print("Метод:", method)
    print("Интенсивность:", strength)
    print("=" * 45)

    # Инициализация детектора и анонимизатора
    detector = FaceDetector()
    anonymizer = FaceAnonymizer()

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Не удалось открыть видео!")

    fps_source = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps_source <= 0:
        fps_source = 25.0

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    results_dir = video_path.parent.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    output_path = results_dir / f"{method}_result.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps_source,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Не удалось создать выходное видео!")

    frame_count = 0
    face_count = 0

    # Измеряем время обработки кадров
    start_time = time.perf_counter()

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # Детекция лиц
            faces = detector.detect(frame)

            face_count += len(faces)

            # Анонимизация
            for face in faces:

                box = face["box"]

                if method == "blur":

                    anonymizer.apply_blur(
                        frame,
                        box,
                        strength
                    )

                elif method == "pixelation":

                    anonymizer.apply_pixelation(
                        frame,
                        box,
                        strength
                    )

            # Сохранение кадра
            writer.write(frame)

            frame_count += 1

            if frame_count % 50 == 0:
                print(
                    f"Обработано кадров: "
                    f"{frame_count}/{total_frames}"
                )

    finally:
        elapsed = time.perf_counter() - start_time

        cap.release()
        writer.release()

    # Расчёт показателей
    processing_fps = (
        frame_count / elapsed if elapsed > 0 else 0
    )

    average_faces = (
        face_count / frame_count if frame_count > 0 else 0
    )

    result = {
        "method": method,
        "strength": strength,
        "frames": frame_count,
        "faces": face_count,
        "average_faces": average_faces,
        "time": elapsed,
        "fps": processing_fps,
        "video": str(output_path)
    }

    print("\nРезультаты:")
    print(f"Кадров: {frame_count}")
    print(f"Обнаружений лиц: {face_count}")
    print(f"Среднее число лиц на кадр: {average_faces:.2f}")
    print(f"Время обработки: {elapsed:.2f} сек.")
    print(f"Производительность: {processing_fps:.2f} FPS")
    print(f"Результат: {output_path}")

    return result


def main():

    project_dir = Path(__file__).resolve().parent

    video_path = (
        project_dir / "videos" / "test_video.mp4"
    )

    if not video_path.exists():
        print("Ошибка: тестовое видео не найдено!")
        return

    # Параметры эксперимента
    experiments = [
        ("blur", 41),
        ("pixelation", 15)
    ]

    results = []

    for method, strength in experiments:

        result = run_experiment(
            video_path,
            method,
            strength
        )

        results.append(result)

    # Сохранение результатов в CSV
    results_path = (
        project_dir / "results" / "experiment_results.csv"
    )

    results_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        results_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file, delimiter=";")

        writer.writerow([
            "Метод",
            "Интенсивность",
            "Кадры",
            "Обнаружения лиц",
            "Среднее число лиц на кадр",
            "Время обработки (сек)",
            "FPS"
        ])

        for result in results:

            writer.writerow([
                result["method"],
                result["strength"],
                result["frames"],
                result["faces"],
                round(result["average_faces"], 2),
                round(result["time"], 2),
                round(result["fps"], 2)
            ])

    print("\n" + "=" * 45)
    print("ЭКСПЕРИМЕНТ ЗАВЕРШЁН")
    print("=" * 45)

    print("Таблица сохранена:")
    print(results_path)


if __name__ == "__main__":
    main()
