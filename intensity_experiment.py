
import cv2
import csv
import time
import statistics
import matplotlib.pyplot as plt

from pathlib import Path

from face_detector import FaceDetector
from anonymizer import FaceAnonymizer


BLUR_VALUES = [11, 21, 31, 41, 51]
PIXELATION_VALUES = [5, 10, 15, 20, 25]

REPEATS = 3


def detect_all_faces(video_path):

    print("\nЭТАП 1. ОБНАРУЖЕНИЕ ЛИЦ")

    detector = FaceDetector()

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Не удалось открыть видео!")

    detections = []
    total_faces = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        faces = detector.detect(frame)

        boxes = [
            face["box"] for face in faces
        ]

        detections.append(boxes)
        total_faces += len(boxes)

        if len(detections) % 100 == 0:
            print(
                f"Обработано кадров: {len(detections)}"
            )

    cap.release()

    print("Детекция завершена.")
    print("Количество кадров:", len(detections))
    print("Обнаружений лиц:", total_faces)

    return detections


def run_single_experiment(
    video_path,
    detections,
    method,
    strength
):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Не удалось открыть видео!")

    anonymizer = FaceAnonymizer()

    frame_count = 0
    anonymization_time = 0.0

    while True:

        ret, frame = cap.read()

        if not ret or frame_count >= len(detections):
            break

        boxes = detections[frame_count]

        start = time.perf_counter()

        for box in boxes:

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

        anonymization_time += (
            time.perf_counter() - start
        )

        frame_count += 1

    cap.release()

    fps = (
        frame_count / anonymization_time
        if anonymization_time > 0 else 0
    )

    return {
        "frames": frame_count,
        "time": anonymization_time,
        "fps": fps
    }


def run_all_experiments(video_path, detections):

    configurations = []

    for value in BLUR_VALUES:
        configurations.append(("blur", value))

    for value in PIXELATION_VALUES:
        configurations.append(("pixelation", value))

    results = []

    total = len(configurations) * REPEATS
    current = 0

    print("\nЭТАП 2. ИССЛЕДОВАНИЕ ИНТЕНСИВНОСТИ")

    for method, strength in configurations:

        for repeat in range(1, REPEATS + 1):

            current += 1

            print(
                f"\nЭксперимент {current}/{total}"
            )

            print("Метод:", method)
            print("Интенсивность:", strength)
            print("Повтор:", repeat)

            result = run_single_experiment(
                video_path,
                detections,
                method,
                strength
            )

            row = {
                "method": method,
                "strength": strength,
                "repeat": repeat,
                "frames": result["frames"],
                "time": result["time"],
                "fps": result["fps"]
            }

            results.append(row)

            print(
                f"Время анонимизации: "
                f"{result['time']:.4f} сек."
            )

            print(
                f"FPS этапа анонимизации: "
                f"{result['fps']:.2f}"
            )

    return results


def calculate_summary(results):

    summary = []

    configurations = sorted(
        set(
            (r["method"], r["strength"])
            for r in results
        )
    )

    for method, strength in configurations:

        group = [
            r for r in results
            if r["method"] == method
            and r["strength"] == strength
        ]

        times = [r["time"] for r in group]
        fps_values = [r["fps"] for r in group]

        summary.append({
            "method": method,
            "strength": strength,
            "frames": group[0]["frames"],
            "average_time": statistics.mean(times),
            "average_fps": statistics.mean(fps_values),
            "time_std": statistics.stdev(times),
            "fps_std": statistics.stdev(fps_values)
        })

    return summary



def save_results(results, summary, results_dir):

    raw_path = results_dir / "intensity_raw.csv"
    summary_path = results_dir / "intensity_summary.csv"

    with open(
        raw_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "method",
                "strength",
                "repeat",
                "frames",
                "time",
                "fps"
            ],
            delimiter=";"
        )

        writer.writeheader()
        writer.writerows(results)

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "method",
                "strength",
                "frames",
                "average_time",
                "average_fps",
                "time_std",
                "fps_std"
            ],
            delimiter=";"
        )

        writer.writeheader()
        writer.writerows(summary)

    print("\nТаблицы сохранены.")



def create_graphs(summary, results_dir):

    methods = {
        "blur": ("Gaussian Blur", "o"),
        "pixelation": ("Pixelation", "s")
    }

    plt.figure(figsize=(9, 5))

    for method, (label, marker) in methods.items():

        group = [
            r for r in summary
            if r["method"] == method
        ]

        x = [r["strength"] for r in group]
        y = [r["average_time"] for r in group]
        errors = [r["time_std"] for r in group]

        plt.errorbar(
            x,
            y,
            yerr=errors,
            marker=marker,
            capsize=4,
            label=label
        )

    plt.title("Зависимость времени анонимизации от интенсивности")
    plt.xlabel("Интенсивность")
    plt.ylabel("Время анонимизации (сек.)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        results_dir / "intensity_time.png",
        dpi=150
    )

    plt.figure(figsize=(9, 5))

    for method, (label, marker) in methods.items():

        group = [
            r for r in summary
            if r["method"] == method
        ]

        x = [r["strength"] for r in group]
        y = [r["average_fps"] for r in group]
        errors = [r["fps_std"] for r in group]

        plt.errorbar(
            x,
            y,
            yerr=errors,
            marker=marker,
            capsize=4,
            label=label
        )

    plt.title("Зависимость FPS от интенсивности")
    plt.xlabel("Интенсивность")
    plt.ylabel("FPS этапа анонимизации")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        results_dir / "intensity_fps.png",
        dpi=150
    )

    plt.show()

    print("\nГрафики сохранены.")


def main():

    project_dir = Path(__file__).resolve().parent

    video_path = (
        project_dir / "videos" / "test_video.mp4"
    )

    results_dir = project_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        print("Ошибка: видео не найдено!")
        return

    
    detections = detect_all_faces(video_path)

    if not detections:
        print("Не удалось обработать кадры видео!")
        return

    results = run_all_experiments(
        video_path,
        detections
    )

    summary = calculate_summary(results)

    save_results(
        results,
        summary,
        results_dir
    )

    create_graphs(
        summary,
        results_dir
    )

    print("\nЭКСПЕРИМЕНТ ЗАВЕРШЁН!")
    print("Результаты находятся в папке results.")


if __name__ == "__main__":
    main()
