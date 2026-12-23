"""
Generate PDF figures for the POVa project report from saved experiment results.

    yolo      - YOLO11 validation mAP50-95 during training.
    rt-detr   - RT-DETR validation mAP50-95 during training.
    trocr     - Training loss, validation exact match and CER.
    pipeline  - End-to-end error rates by vehicle type and plate layout.

Figures are saved in doc/figures/ by default. Existing figures are updated.

Usage (from the project root):
    python src/plots.py yolo
    python src/plots.py rt-detr
    python src/plots.py trocr
    python src/plots.py yolo rt-detr trocr

    python src/plots.py pipeline \
        --yolo-summary results/pipeline/yolo11m-960+trocr-base-printed_seed83/summary_test.json \
        --rtdetr-summary results/pipeline/rtdetr-x-960+trocr-base-printed_seed83/summary_test.json
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, MaxNLocator, PercentFormatter, MultipleLocator

from config import BASE_DIR, DEFAULT_TRAIN_SEED, RESULTS_DIR


OUTPUT_DIR = BASE_DIR / "doc" / "figures"

# Shared report style. Edit these values to adjust all plots.
FIGSIZE = (4.0, 3.0)
COLORS = {
    "yolo": ("#60A5FA", "#1E3A8A"),
    "rt-detr": ("#C084FC", "#6B21A8"),
    "trocr": ("#D45959", "#8B3434"),
}
LINESTYLES = {640: "-", 960: "--"}
DETECTION_YLIM = (0.90, 0.97)
MAP_COLUMN = "metrics/mAP50-95(B)"

DETECTORS = {
    "yolo": (("yolo11s", "YOLO11s"), ("yolo11m", "YOLO11m")),
    "rt-detr": (("rtdetr-l", "RT-DETR-L"), ("rtdetr-x", "RT-DETR-X")),
}

OCR_RUNS = {
    "TrOCR Small": f"trocr-small-printed_seed{DEFAULT_TRAIN_SEED}",
    "TrOCR Base": f"trocr-base-printed_seed{DEFAULT_TRAIN_SEED}",
}

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.6,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        # Ultralytics may include leading spaces in column names.
        return [
            {key.strip(): value.strip() for key, value in row.items()}
            for row in csv.DictReader(file)
        ]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def column(rows, name):
    return [float(row[name]) for row in rows]


def save_figure(fig, path):
    exists = path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f'{"Updated" if exists else "Created"}: "{path}"')


def plot_detector_training(family, output_dir):
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")

    for index, (model, label) in enumerate(DETECTORS[family]):
        color = COLORS[family][index]

        for size in (640, 960):
            run_name = f"{model}_{size}_seed{DEFAULT_TRAIN_SEED}"
            path = RESULTS_DIR / "detection" / run_name / "results.csv"
            rows = read_csv(path)

            epochs = column(rows, "epoch")
            scores = column(rows, MAP_COLUMN)

            ax.plot(
                epochs, scores,
                color=color,
                linestyle=LINESTYLES[size],
                linewidth=1.5,
                label=f"{label}, {size}",
            )

            # Mark the peak recorded validation mAP (not necessarily the
            # exact saved checkpoint if multiple epochs tie after rounding).
            best = max(range(len(scores)), key=scores.__getitem__)
            ax.scatter(epochs[best], scores[best], color=color, s=22, zorder=3)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation mAP@50–95")
    ax.set_xlim(1, 50)
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 20, 30, 40, 50]))
    ax.set_ylim(*DETECTION_YLIM)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_locator(MultipleLocator(0.01))
    ax.legend(loc="lower right", ncol=2, frameon=False)

    save_figure(fig, output_dir / f"{family.replace('-', '')}_training.pdf")


def plot_yolo_training(output_dir):
    plot_detector_training("yolo", output_dir)


def plot_rtdetr_training(output_dir):
    plot_detector_training("rt-detr", output_dir)


def plot_ocr_metric(metric, ylabel, filename, output_dir, mark_best=False, ylim=None):
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")

    for index, (label, run_name) in enumerate(OCR_RUNS.items()):
        run_dir = RESULTS_DIR / "ocr" / run_name
        rows = read_csv(run_dir / "history.csv")

        epochs = column(rows, "epoch")
        values = column(rows, metric)
        color = COLORS["trocr"][index]
        ax.plot(epochs, values, color=color, label=label)

        if mark_best:
            best_epoch = read_json(run_dir / "summary.json")["best"]["epoch"]
            best = epochs.index(best_epoch)
            ax.scatter(epochs[best], values[best], color=color, s=25, zorder=3)

    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if metric != "train_loss":
        ax.yaxis.set_major_formatter(PercentFormatter(1))

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.legend(frameon=False)
    save_figure(fig, output_dir / filename)


def plot_trocr_loss(output_dir):
    plot_ocr_metric("train_loss", "Training loss", "trocr_loss.pdf", output_dir, ylim=(0, 2.1))


def plot_trocr_accuracy(output_dir):
    plot_ocr_metric(
        "val_exact_match", "Validation exact match",
        "trocr_accuracy.pdf", output_dir, mark_best=True, ylim=(0.85, 1.0),
    )


def plot_trocr_cer(output_dir):
    plot_ocr_metric(
        "val_cer", "Validation CER",
        "trocr_cer.pdf", output_dir, mark_best=True, ylim=(0, 0.03),
    )


def plot_pipeline_categories(yolo_path, rtdetr_path, group, filename, output_dir):
    yolo = read_json(yolo_path)
    rtdetr = read_json(rtdetr_path)

    if yolo["setup"]["split"] != "test" or rtdetr["setup"]["split"] != "test":
        raise ValueError("Both pipeline summaries must use the test split.")
    if yolo["setup"]["ocr"] != rtdetr["setup"]["ocr"]:
        raise ValueError("Both pipelines must use the same TrOCR run.")

    categories = sorted(yolo[group])
    if set(categories) != set(rtdetr[group]):
        raise ValueError(f"Different categories in {group}")

    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    positions = list(range(len(categories)))
    width = 0.34

    for index, (family, summary) in enumerate((
        ("yolo", yolo), ("rt-detr", rtdetr),
    )):
        offset = (index - 0.5) * width
        setup = summary["setup"]
        model_name = dict(DETECTORS[family])[setup["detector"]]
        label = f"{model_name}, {setup['imgsz']}"

        bars = ax.bar(
            [x + offset for x in positions],
            [1 - summary[group][key]["exact_match"] for key in categories],
            width, color=COLORS[family][0], label=label,
        )

        ax.bar_label(
            bars,
            labels=[f"{bar.get_height():.2%}" for bar in bars],
            padding=3,
            fontsize=8,
        )

    ax.set_xticks(positions, [key.capitalize() for key in categories])
    ax.set_ylabel("End-to-end error rate")
    ax.set_ylim(0, 0.025)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.yaxis.set_major_locator(MultipleLocator(0.005))
    ax.legend(loc="upper right", frameon=False)
    ax.set_axisbelow(True)
    save_figure(fig, output_dir / filename)


def plot_accuracy_speed(path, output_dir):
    """CSV columns: model,imgsz,map50_95,detector_ms (mAP in [0, 1])."""
    rows = read_csv(path)
    fig, ax = plt.subplots(figsize=(6.0, 3.5), layout="constrained")

    for family, marker in (("yolo", "o"), ("rt-detr", "s")):
        selected = [
            row for row in rows
            if row["model"].lower().startswith(
                "yolo" if family == "yolo" else "rtdetr"
            )
        ]
        if family == "rt-detr":
            selected += [
                row for row in rows
                if row["model"].lower().startswith("rt-detr")
            ]

        if not selected:
            continue

        color = COLORS[family][0]
        times = column(selected, "detector_ms")
        scores = column(selected, "map50_95")
        ax.scatter(times, scores, s=36, color=color, marker=marker, label="YOLO11" if family == "yolo" else "RT-DETR")
        for row, x, y in zip(selected, times, scores):
            ax.annotate(
                f"{row['model']} ({row['imgsz']})", (x, y),
                xytext=(5, 5), textcoords="offset points", fontsize=8,
            )

    ax.set_xlabel("Detector time (ms/image)")
    ax.set_ylabel("Test mAP@50–95")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.margins(x=0.2, y=0.2)
    ax.legend(frameon=False)
    save_figure(fig, output_dir / "accuracy_speed.pdf")


def main():
    parser = argparse.ArgumentParser(description="Generate report figures")
    parser.add_argument(
        "parts", nargs="+",
        choices=["yolo", "rt-detr", "trocr", "pipeline", "speed"],
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--yolo-summary", type=Path)
    parser.add_argument("--rtdetr-summary", type=Path)
    parser.add_argument("--speed-csv", type=Path)
    args = parser.parse_args()

    if "pipeline" in args.parts:
        if not args.yolo_summary or not args.rtdetr_summary:
            parser.error("pipeline requires --yolo-summary and --rtdetr-summary")
    if "speed" in args.parts and not args.speed_csv:
        parser.error("speed requires --speed-csv")

    for part in dict.fromkeys(args.parts):
        if part == "yolo":
            plot_yolo_training(args.output_dir)
        elif part == "rt-detr":
            plot_rtdetr_training(args.output_dir)
        elif part == "trocr":
            plot_trocr_loss(args.output_dir)
            plot_trocr_accuracy(args.output_dir)
            plot_trocr_cer(args.output_dir)
        elif part == "pipeline":
            for group, filename in (
                ("by_type", "pipeline_vehicle_type.pdf"),
                ("by_layout", "pipeline_plate_layout.pdf"),
            ):
                plot_pipeline_categories(
                    args.yolo_summary, args.rtdetr_summary,
                    group, filename, args.output_dir,
                )
        elif part == "speed":
            plot_accuracy_speed(args.speed_csv, args.output_dir)


if __name__ == "__main__":
    main()
