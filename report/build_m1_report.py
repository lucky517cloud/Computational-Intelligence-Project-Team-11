"""Build the current evidence-based Milestone 1 report draft from run records."""

from __future__ import annotations

import csv
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import statistics
import subprocess
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Flowable,
    Image,
    LongTable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.lib.utils import ImageReader


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "report" / "Milestone1_Report_Draft.pdf"
RUNS = ROOT / "results" / "runs"
FIGURES = ROOT / "results" / "figures"
TODAY = date(2026, 12, 9)

CLASS_NAMES = [
    "agama", "boa constrictor", "horned viper", "Chihuahua", "Japanese spaniel",
    "joystick", "monitor", "radio telescope", "stopwatch", "bubble",
]
CLASS_COUNTS = [
    (1170, 130, 50, 117), (1170, 130, 50, 117), (1170, 130, 50, 117),
    (1170, 130, 50, 117), (695, 77, 50, 70), (1170, 130, 50, 117),
    (1170, 130, 50, 117), (1170, 130, 50, 117), (976, 108, 50, 98),
    (1170, 130, 50, 117),
]
MEMBERS = {
    "Member 1": "Data and Generation",
    "Member 2": "VAE and VAE-GAN",
    "Member 3": "Latent Analysis and Comparison",
    "Member 4": "Fine-tuning and Augmentation",
    "Member 5": "Training Framework and Optimisers",
}
AUTHOR_TO_MEMBER = {
    "nadanoureldeen136@gmail.com": "Member 1",
    "raedh5653@gmail.com": "Member 2",
    "h01009306482@gmail.com": "Member 3",
    "2300174@eng.asu.edu.eg": "Member 4",
    "youssefalaa2098@gmail.com": "Member 5",
}
RUN_GROUPS = {
    "Member 2": ["vae_default", "vae_z64", "vae_z256", "vae_beta0.5", "vae_beta4", "vae_nowarm"],
    "Member 3": [f"probe_{kind}_t{i}" for kind in ("linear", "mlp") for i in range(1, 9)],
    "Member 4": [
        "supervised_t01_default", "supervised_t02_lr3e-4", "supervised_t03_lr3e-3",
        "supervised_t04_wd1e-3", "supervised_t05_do0", "supervised_t06_do05",
        "supervised_t07_h512", "supervised_t08_wd1e-2", "finetune_t01_default",
        "finetune_t02_lr1e-4", "finetune_t03_lr1e-3", "finetune_t04_from_conv3",
        "finetune_t05_from_conv4", "finetune_t06_do05", "finetune_t07_h512",
        "finetune_t08_wd1e-3",
    ] + [f"{family}_10pct_s{seed}" for family in ("supervised", "finetune") for seed in (42, 123, 456)],
}
ALL_RUN_IDS = [run_id for group in RUN_GROUPS.values() for run_id in group]


def read_run(run_id: str) -> dict[str, Any]:
    path = RUNS / f"{run_id}.json"
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def run_id(record: dict[str, Any]) -> str:
    return str(record.get("run_id") or record.get("run_name"))


def val_metrics(record: dict[str, Any]) -> dict[str, Any]:
    metrics = record.get("metrics", {})
    detailed = metrics.get("best_val_detailed") if isinstance(metrics, dict) else None
    if isinstance(detailed, dict):
        return detailed
    return record.get("metrics_val", {})


def duration_seconds(record: dict[str, Any]) -> float:
    training = record.get("training", {})
    return float(
        training.get("run_duration_seconds")
        or record.get("training_time_sec")
        or record.get("cumulative_training_seconds")
        or 0.0
    )


def owner_for(run_id_value: str) -> str:
    if run_id_value.startswith("vae_"):
        return "Member 2"
    if run_id_value.startswith("probe_"):
        return "Member 3"
    if run_id_value.startswith(("supervised_", "finetune_")):
        return "Member 4"
    return "Member 5"


def hardware_label(record: dict[str, Any]) -> str:
    hardware = record.get("hardware")
    if isinstance(hardware, str):
        return hardware
    if isinstance(hardware, dict):
        gpus = hardware.get("gpu_devices") or []
        if gpus:
            return f"{', '.join(gpus)}; model not recorded"
    return "not recorded"


def fmt_seconds(value: float) -> str:
    return f"{value:.1f}"


def metrics_table(run_ids: list[str], headers: list[str], row_fn, widths: list[float]) -> LongTable:
    data = [headers] + [row_fn(rid) for rid in run_ids]
    table = LongTable(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#18324b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("LEADING", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#c6d0d8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6f8")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return table


def basic_table(data: list[list[Any]], widths: list[float], *, font_size: float = 8.2) -> Table:
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#18324b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), font_size + 1.5),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#c6d0d8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6f8")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return table


class ArchitectureFlow(Flowable):
    """Small vector block diagram with arrows between same-row blocks."""

    def __init__(self, title: str, rows: list[list[str]], height: float = 105):
        super().__init__()
        self.title = title
        self.rows = rows
        self.height = height

    def wrap(self, avail_width, avail_height):
        self.width = avail_width
        return avail_width, self.height

    def draw(self):
        c = self.canv
        c.setFont("Helvetica-Bold", 8.2)
        c.setFillColor(colors.HexColor("#18324b"))
        c.drawString(0, self.height - 11, self.title)
        row_height = 32
        top = self.height - 20
        gap = 5
        for row_no, labels in enumerate(self.rows):
            count = max(1, len(labels))
            box_width = (self.width - gap * (count - 1)) / count
            y = top - (row_no + 1) * (row_height + 11)
            for idx, label in enumerate(labels):
                x = idx * (box_width + gap)
                c.setFillColor(colors.HexColor("#e9f1f6") if idx % 2 == 0 else colors.HexColor("#f4f7f9"))
                c.setStrokeColor(colors.HexColor("#4a718d"))
                c.roundRect(x, y, box_width, row_height, 4, fill=1, stroke=1)
                lines = label.split("\n")
                c.setFillColor(colors.HexColor("#172a3a"))
                c.setFont("Helvetica", 6.8)
                line_height = 8
                text_y = y + row_height / 2 + (len(lines) - 1) * line_height / 2 - 2
                for line in lines:
                    c.drawCentredString(x + box_width / 2, text_y, line[:48])
                    text_y -= line_height
                if idx < count - 1:
                    sx = x + box_width + 1
                    ex = sx + gap - 2
                    cy = y + row_height / 2
                    c.setStrokeColor(colors.HexColor("#4a718d"))
                    c.line(sx, cy, ex, cy)
                    c.line(ex, cy, ex - 2.5, cy + 2)
                    c.line(ex, cy, ex - 2.5, cy - 2)


class WeeklyCommitChart(Flowable):
    def __init__(self, counts: dict[str, dict[date, int]], weeks: list[date], height: float = 160):
        super().__init__()
        self.counts = counts
        self.weeks = weeks
        self.height = height

    def wrap(self, avail_width, avail_height):
        self.width = avail_width
        return avail_width, self.height

    def draw(self):
        c = self.canv
        members = list(MEMBERS)
        palette = ["#2d6a8a", "#68a0a7", "#e09f3e", "#8f6aa8", "#5d8a66"]
        left, right, bottom, top = 34, self.width - 8, 34, self.height - 25
        plot_w, plot_h = right - left, top - bottom
        maximum = max((n for row in self.counts.values() for n in row.values()), default=1)
        maximum = max(maximum, 1)
        c.setStrokeColor(colors.HexColor("#8a9aa6"))
        c.line(left, bottom, right, bottom)
        c.line(left, bottom, left, top)
        for tick in range(0, maximum + 1, max(1, (maximum + 3) // 4)):
            y = bottom + plot_h * tick / maximum
            c.setStrokeColor(colors.HexColor("#e0e5e9"))
            c.line(left, y, right, y)
            c.setFillColor(colors.HexColor("#455560"))
            c.setFont("Helvetica", 6.5)
            c.drawRightString(left - 4, y - 2, str(tick))
        group_w = plot_w / max(1, len(self.weeks))
        bar_w = min(8, group_w / (len(members) + 2))
        for wi, week in enumerate(self.weeks):
            center = left + group_w * (wi + 0.5)
            c.setFillColor(colors.HexColor("#455560"))
            c.setFont("Helvetica", 6.5)
            c.drawCentredString(center, bottom - 12, week.strftime("%d %b"))
            total_bar_width = bar_w * len(members)
            start = center - total_bar_width / 2
            for mi, member in enumerate(members):
                count = self.counts.get(member, {}).get(week, 0)
                bar_h = plot_h * count / maximum
                c.setFillColor(colors.HexColor(palette[mi]))
                c.rect(start + mi * bar_w, bottom, bar_w - 1, bar_h, fill=1, stroke=0)
        legend_y = 5
        legend_x = left
        for mi, member in enumerate(members):
            c.setFillColor(colors.HexColor(palette[mi]))
            c.rect(legend_x, legend_y, 6, 6, fill=1, stroke=0)
            c.setFillColor(colors.HexColor("#243746"))
            c.setFont("Helvetica", 6.2)
            c.drawString(legend_x + 8, legend_y, member)
            legend_x += 83


def image_flowable(path: Path, max_width: float, max_height: float) -> Image:
    iw, ih = ImageReader(str(path)).getSize()
    scale = min(max_width / iw, max_height / ih)
    return Image(str(path), width=iw * scale, height=ih * scale)


def image_pair(left: tuple[str, str], right: tuple[str, str], styles, width: float) -> Table:
    col_width = (width - 10) / 2
    cells = []
    for filename, caption in (left, right):
        path = FIGURES / filename
        if path.exists():
            image = image_flowable(path, col_width, 115)
            cells.append([image, Paragraph(caption, styles["SmallCaption"])])
        else:
            cells.append([Paragraph(f"Missing figure: {filename}", styles["SmallCaption"])])
    table = Table([[cells[0], cells[1]]], colWidths=[col_width, col_width])
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return table


def git_contributions() -> tuple[list[list[Any]], dict[str, dict[date, int]], list[date]]:
    cmd = ["git", "-C", str(ROOT), "log", "Milestone1", "--no-merges", "--format=%ae|%ad", "--date=short"]
    try:
        raw = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
    except Exception:
        raw = ""
    counts = {member: {} for member in MEMBERS}
    days = {member: set() for member in MEMBERS}
    for line in raw.splitlines():
        if "|" not in line:
            continue
        email, day_text = line.split("|", 1)
        member = AUTHOR_TO_MEMBER.get(email.strip().lower())
        if not member:
            continue
        day = date.fromisoformat(day_text[:10])
        week = day - timedelta(days=day.weekday())
        counts[member][week] = counts[member].get(week, 0) + 1
        days[member].add(day)
    weeks = sorted({week for row in counts.values() for week in row})
    rows = [["Member", "Technical role", "Commits", "Active days"]]
    for member, role in MEMBERS.items():
        rows.append([member, role, sum(counts[member].values()), len(days[member])])
    return rows, counts, weeks


def pdf_styles():
    base = getSampleStyleSheet()
    return {
        "Title": ParagraphStyle("ReportTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=21, leading=25, textColor=colors.HexColor("#18324b"), spaceAfter=8),
        "Subtitle": ParagraphStyle("Subtitle", parent=base["Normal"], fontName="Helvetica", fontSize=10, leading=14, textColor=colors.HexColor("#526573"), spaceAfter=8),
        "H1": ParagraphStyle("Section", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=15, leading=18, textColor=colors.HexColor("#18324b"), spaceBefore=8, spaceAfter=7, keepWithNext=True),
        "H2": ParagraphStyle("Subsection", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, leading=13, textColor=colors.HexColor("#2d6a8a"), spaceBefore=6, spaceAfter=4, keepWithNext=True),
        "Body": ParagraphStyle("BodyText", parent=base["BodyText"], fontName="Helvetica", fontSize=8.8, leading=12, textColor=colors.HexColor("#23313a"), spaceAfter=5),
        "Small": ParagraphStyle("SmallText", parent=base["BodyText"], fontName="Helvetica", fontSize=7.2, leading=9.2, textColor=colors.HexColor("#34434d"), spaceAfter=3),
        "SmallCaption": ParagraphStyle("Caption", parent=base["BodyText"], fontName="Helvetica", fontSize=7, leading=8.5, textColor=colors.HexColor("#3d4d57"), alignment=TA_CENTER, spaceBefore=2, spaceAfter=3),
        "Callout": ParagraphStyle("Callout", parent=base["BodyText"], fontName="Helvetica-Bold", fontSize=9.2, leading=12.5, textColor=colors.HexColor("#8a4d00"), backColor=colors.HexColor("#fff4dc"), borderColor=colors.HexColor("#e2b66e"), borderWidth=0.6, borderPadding=7, spaceBefore=5, spaceAfter=8),
    }


def header_footer(canvas, doc):
    canvas.saveState()
    page_w, page_h = A4
    canvas.setStrokeColor(colors.HexColor("#d7e0e7"))
    canvas.line(doc.leftMargin, page_h - 16 * mm, page_w - doc.rightMargin, page_h - 16 * mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#62727e"))
    canvas.drawString(doc.leftMargin, page_h - 12 * mm, "CSE473 Computational Intelligence | Team T42 | Milestone 1")
    canvas.drawRightString(page_w - doc.rightMargin, page_h - 12 * mm, "WORKING DRAFT")
    canvas.line(doc.leftMargin, 14 * mm, page_w - doc.rightMargin, 14 * mm)
    canvas.drawString(doc.leftMargin, 9 * mm, "Evidence compiled from repository records as of 9 Dec 2026")
    canvas.drawRightString(page_w - doc.rightMargin, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_story(styles, doc):
    story = []
    width = doc.width
    body = lambda text: Paragraph(text, styles["Body"])
    h1 = lambda text: Paragraph(text, styles["H1"])
    h2 = lambda text: Paragraph(text, styles["H2"])

    # 1. One-page summary.
    story.append(Paragraph("Milestone 1 Report", styles["Title"]))
    story.append(Paragraph("Learning ImageNet Representations with VAEs and GANs | Team T42", styles["Subtitle"]))
    story.append(Paragraph("WORKING DRAFT - the ResNet runs and framework smoke-test record are not present in this checkout yet.", styles["Callout"]))
    story.append(body("<b>Main finding.</b> The selected VAE was <i>vae_z256</i>, with the lowest validation negative ELBO (822.4). The best recorded 100%-label classifier was the supervised encoder model (VAL macro-F1 0.686; one-time TEST macro-F1 0.644). At 10% labels, fine-tuning had higher mean VAL macro-F1 than the supervised baseline (0.408 vs 0.383), but the gap (0.025) was smaller than the larger seed SD (0.044), so the three-seed comparison is inconclusive."))
    summary_data = [
        ["Evidence", "Current result"],
        ["Dataset", "12,756 RGB images at 64 x 64; TRAIN 11,031, VAL 1,225, TEST 500"],
        ["M1 run records", "44 expected records present; 25 completed and 19 early-stopped; no failures"],
        ["VAE choice", "vae_z256; VAL negative ELBO 822.4; 256/256 active units"],
        ["Probe winners", "Linear: 0.404 VAL accuracy / 0.403 macro-F1; MLP: 0.446 / 0.446"],
        ["Classifier winners", "Supervised: 0.681 / 0.686 VAL; fine-tuned: 0.660 / 0.667 VAL"],
        ["TEST (500 images each)", "Supervised: 0.644 accuracy / 0.644 macro-F1; fine-tuned: 0.620 / 0.621"],
        ["Cost so far", "6,393.7 s (1.78 h) summed across the 44 recorded runs; excludes pending M5 work"],
    ]
    story.append(basic_table(summary_data, [105, width - 105], font_size=7.8))
    story.append(Spacer(1, 6))
    story.append(body("<b>Status.</b> All six 10%-label seed runs already exist and were not repeated. This draft is not submission-ready: three configured ResNet trials still need GPU runs, the real-data smoke record is absent from this checkout, and the canonical Table 1.3 and Table 1.4 CSVs are not present. The tables below are derived directly from available run records to show the current evidence."))
    story.append(body("<b>Interpretation.</b> The unsupervised representation is useful but does not match the supervised classifiers on this task. Fine-tuning did not beat the random-initialized baseline at 100% labels, while its apparent 10% advantage is smaller than seed-to-seed variation."))
    story.append(PageBreak())

    # 2. Data and splits.
    story.append(h1("2. Data and splits"))
    story.append(body("The project subset uses ten ImageNet-1k (ILSVRC-2012) classes obtained from the Kaggle ImageNet Object Localization Challenge data. Images were converted to RGB, resized with the shorter side at 64 pixels using Lanczos, center-cropped to 64 x 64, and stored as uint8. The loader converts values to float32 in [-1, 1]. The stored array has keys x and y, shape (12,756, 64, 64, 3), and size about 127.6 MiB."))
    story.append(body("TRAIN/VAL were created from the selected training folders using a stratified 10% validation split (seed 0). The TEST set contains the 50 official ILSVRC validation images per class and was reserved for final evaluation only. The fixed label-efficient subset is a per-class 10% sample of TRAIN (seed 1). The delivered files were checked: the index sets are disjoint, and all 1,104 label-efficient indices are inside TRAIN. The SHA-256 of x bytes matches the dataset config: d895e638b716fa54610059aa4cfbefd847a96d04380f87d7de3dc8601db9ed5a."))
    class_data = [["Label", "Class", "TRAIN", "VAL", "TEST", "10% TRAIN"]]
    for i, (name, counts) in enumerate(zip(CLASS_NAMES, CLASS_COUNTS)):
        class_data.append([i, name, *counts])
    class_data.append(["", "TOTAL", 11031, 1225, 500, 1104])
    story.append(basic_table(class_data, [34, 145, 65, 55, 55, width - 354], font_size=7.2))
    story.append(body("<b>Interpretation.</b> The split counts sum to the array size. Two training classes have fewer images than the others (Japanese spaniel and stopwatch), but TEST remains balanced at 50 images per class. The 10% subset preserves the same class proportions and does not include VAL or TEST."))
    story.append(Spacer(1, 4))
    story.append(Paragraph("Sources: configs/dataset.yaml; src/data/build_subset.py; verified local subset_64.npz and index CSVs.", styles["Small"]))
    story.append(PageBreak())

    # 3. Methods.
    story.append(h1("3. Methods"))
    story.append(h2("VAE settings study (Member 2)"))
    story.append(body("Six runs used seed 42, all TRAIN images, a 50-epoch budget, batch size 128, and Adam at learning rate 0.001. Each changed one setting from the default: latent size (64 or 256), beta (0.5 or 4), or KL warm-up (off). The encoder produces a mean and log-variance; z is sampled with the reparameterization trick. The decoder assumes fixed Gaussian observation variance 0.5, so the reconstruction term is summed squared error over the 12,288 pixels. The objective is summed squared error plus beta times summed KL divergence. The comparable selection score is validation negative ELBO evaluated with beta=1; lower is better."))
    story.append(h2("Frozen latent probes (Member 3)"))
    story.append(body("The chosen vae_z256 encoder was frozen. The 256-dimensional latent means were standardized using TRAIN statistics, then used by a linear classifier or a one-hidden-layer MLP. Each model had eight trials, seed 42, up to 200 epochs, batch size 256, and early stopping after 15 epochs without validation-loss improvement. The winners were chosen by validation macro-F1."))
    story.append(h2("Encoder classifiers and label efficiency (Member 4)"))
    story.append(body("The supervised baseline and fine-tuned model share a z_mean encoder plus classifier head. The supervised model starts from random initialization; the fine-tuned model starts from the chosen VAE encoder weights and updates the full encoder. Eight hyperparameter trials per model used 100% TRAIN labels, seed 42, AdamW with cosine decay, base learning rate 0.001, weight decay 0.0001, horizontal flip and 10% reflect translation, a 4,500-step ceiling, validation every 90 steps, and patience 5 on validation loss. The winners were chosen by validation macro-F1. Those frozen settings were reused on the fixed 10% subset with seeds 42, 123, and 456."))
    story.append(h2("M5 ResNet-type classifier: frozen plan, runs pending"))
    story.append(body("A random-initialized ResNet-18-type model has been implemented. The current frozen config compares three learning rates (3e-4, 1e-3, 3e-3), with all other settings fixed: 100% TRAIN, seed 42, AdamW weight decay 1e-4, cosine decay, the same classifier augmentation, VAL-loss early stopping, and a 4,500-step ceiling. The runner does not read TEST. No ResNet metrics are reported because these three runs have not been performed."))
    story.append(h2("Losses and decision rules"))
    story.append(body("Classifier and probe heads output ten raw logits and use sparse categorical cross-entropy. Accuracy and macro-F1 are computed on VAL for selection. TEST is evaluated once for the two recorded final encoder-classifier winners. For the 10% study, report mean and sample standard deviation over three seeds; a difference counts as reliable only when it exceeds the larger standard deviation."))
    story.append(PageBreak())

    # 4. Network architectures.
    story.append(h1("4. Network architectures"))
    story.append(body("All image models accept NHWC RGB tensors of shape 64 x 64 x 3. Classifiers return ten logits. In the diagrams, arrows show the data path and block sizes are schematic."))
    story.append(ArchitectureFlow("Chosen VAE: encoder and reparameterization", [["Image\n64x64x3", "Conv2D\n32 to 64 to 128 to 256", "Flatten\n4096", "Mean and log variance\n256 each", "Sample z\n256"]], height=65))
    story.append(ArchitectureFlow("Chosen VAE: decoder", [["z\n256", "Dense + reshape\n4x4x256", "Conv2DTranspose\n128 to 64 to 32", "Conv2DTranspose + tanh\n64x64x3"]], height=65))
    story.append(body("The chosen VAE has 3,926,915 parameters: 2,486,080 in the encoder and 1,440,835 in the decoder. It was trained from scratch; no weights were frozen or pretrained during VAE training."))
    story.append(ArchitectureFlow("Encoder classifier", [["Image\n64x64x3", "Conv encoder\n32, 64, 128, 256", "z_mean\n256", "Optional Dense\n512 (supervised)", "Dropout 0.2\nthen Dense 10", "Logits\n10"]], height=65))
    story.append(body("The fine-tuned winner has 1,439,818 trainable parameters; all encoder layers were initialized from vae_z256 and fine-tuned. The supervised winner has 1,573,962 trainable parameters and starts from random initialization, with a 512-unit hidden layer. No layers are frozen in either selected classifier."))
    story.append(ArchitectureFlow("Frozen-encoder probes", [["Image\n64x64x3", "Frozen vae_z256\nencoder", "z_mean\n256", "TRAIN standardizer", "Linear / Dense 512\nMLP", "Logits\n10"]], height=65))
    story.append(body("The z_mean-only probe encoder has 1,437,248 parameters; the separate VAE log-variance head is not part of these classifiers. The linear head has 2,570 trainable parameters (1,439,818 total); the MLP head has 136,714 trainable parameters (1,573,962 total). The encoder is pretrained by the VAE but frozen for both probes; only the probe head is trained."))
    story.append(ArchitectureFlow("Implemented ResNet-type model; trials pending", [["Image\n64x64x3", "3x3 stem\n32 channels", "4 stages\n32 / 64 / 128 / 256", "Global average\npooling", "Dense\n10 logits"]], height=65))
    story.append(body("The ResNet uses two basic residual blocks per stage, no max-pooling stem, random initialization, and no pretrained weights. Its code-level parameter count is 2,802,410, including batch-normalization state; all parameters are trainable. The run record will confirm this count after GPU execution. The architecture diagram is included as the implemented design; its experimental result is pending."))
    story.append(PageBreak())

    # 5. Protocol and per-run cost.
    story.append(h1("5. Protocol"))
    story.append(body("Every model choice was made on TRAIN/VAL. The TEST index file is protected by the loader and was used only for the final evaluation records. VAE, probe, and 100%-label classifier studies used seed 42. The six label-efficiency runs used seeds 42, 123, and 456 on the same fixed subset. The records show 25 runs with status completed and 19 with status early_stopped; both are successful terminal outcomes under the recorded protocols."))
    records = {rid: read_run(rid) for rid in ALL_RUN_IDS if (RUNS / f"{rid}.json").exists()}
    total_secs = sum(duration_seconds(rec) for rec in records.values())
    story.append(body(f"<b>Reported compute time to date:</b> {total_secs:,.1f} seconds ({total_secs/3600:.2f} hours) summed across all 44 available M1 run records. This total excludes the missing real-data smoke record and the pending M5 ResNet trials; resumed-run durations use the cumulative time in each record."))
    story.append(body("Hardware in the records: 22 runs identify a Tesla T4; the other 22 record a Linux GPU device as GPU:0 but omit its model. Those 22 records report TensorFlow 2.21.0 and Python 3.13.16. Per-run hardware and elapsed seconds follow."))
    ledger = [["Run", "Member", "Seed", "Status", "Seconds", "Recorded hardware"]]
    for rid in ALL_RUN_IDS:
        rec = records.get(rid)
        if not rec:
            continue
        ledger.append([rid, owner_for(rid), rec.get("seed", ""), rec.get("status", ""), fmt_seconds(duration_seconds(rec)), hardware_label(rec)])
    run_table = LongTable(ledger, colWidths=[115, 47, 31, 54, 45, width - 292], repeatRows=1, hAlign="LEFT")
    run_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#18324b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.5),
        ("LEADING", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#c6d0d8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6f8")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(run_table)
    story.append(PageBreak())

    # 6. Results.
    story.append(h1("6. Results"))
    story.append(h2("Table 1.1 - Dataset and split counts"))
    story.append(body("See the per-class split table in Section 2. It includes all ten classes and the fixed 10%-label subset."))
    story.append(h2("Table 1.2 - VAE settings study"))
    with (ROOT / "results" / "tables" / "table_1_2_vae_settings.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        vae_rows = list(csv.DictReader(stream))
    vae_data = [["Run", "z", "Beta", "Warm-up", "Neg. ELBO", "Recon", "KL", "MSE [0,1]", "Active", "Time s"]]
    for row in vae_rows:
        vae_data.append([row["run"], row["latent_dim"], row["beta"], row["kl_warmup"], row["neg_elbo"], row["recon"], row["kl"], row["mse_01"], row["active_units"], row["training_time_sec"]])
    story.append(basic_table(vae_data, [82, 25, 28, 43, 56, 49, 44, 43, 40, width - 410], font_size=6.7))
    story.append(body("<b>Interpretation and prediction.</b> The pre-run prediction expected z256 to be similar to the default. It performed slightly better: negative ELBO fell from 844.2 to 822.4 (2.6%). z64 was much worse (970.8). The beta=0.5 run improved pixel reconstruction but scored worse on the common beta=1 negative ELBO; beta=4 reduced KL but also worsened reconstruction. The selected z256 model used all 256 active units and cost about 6 seconds more than default."))
    story.append(image_pair(("reconstructions_val.png", "Figure 1. VAE reconstructions on VAL."), ("vae_z256_active_units.png", "Figure 2. Active latent dimensions for vae_z256."), styles, width))
    story.append(body("<b>Figure interpretation.</b> The reconstructions retain coarse object structure but are visibly smoother than the inputs, consistent with the fixed-variance Gaussian pixel likelihood. All 256 dimensions pass the active-unit threshold, so the chosen latent does not show unit collapse under this measure."))
    story.append(PageBreak())

    story.append(h2("Latent-space analysis figures"))
    story.append(image_pair(("vae_z256_tsne.png", "Figure 3. t-SNE of frozen vae_z256 means."), ("vae_z256_umap.png", "Figure 4. UMAP of frozen vae_z256 means."), styles, width))
    story.append(body("<b>Figure interpretation.</b> Both 2-D projections show some class structure, but substantial overlap remains. The plots are qualitative projections and do not establish classifier performance; the probe runs provide that measurement."))
    story.append(image_pair(("vae_z256_traversals.png", "Figure 5. Latent traversals."), ("vae_z256_interpolations.png", "Figure 6. Interpolations in latent space."), styles, width))
    story.append(body("<b>Figure interpretation.</b> Traversals change visible image attributes as latent coordinates move, while interpolations vary smoothly between endpoints. These outputs indicate the decoder responds to latent changes, though pixel-level reconstructions remain blurry."))
    story.append(image_pair(("vae_z256_class_overlap.png", "Figure 7. Class-overlap summary."), ("vae_z256_class_overlap_std.png", "Figure 8. Class-overlap variability."), styles, width))
    story.append(body("<b>Figure interpretation.</b> The overlap diagnostics show only modest class organization, which agrees with the moderate probe scores and with Member 3's pre-run expectation of overlapping categories."))
    story.append(image_pair(("vae_z256_hubs.png", "Figure 9. Latent-space hubness."), ("vae_z256_overlap_0_2.png", "Figure 10. Example class overlap: agama and horned viper."), styles, width))
    story.append(body("<b>Figure interpretation.</b> Hubness is uneven across latent points, so nearest-neighbour structure is not uniform. The agama/horned-viper example also shows why nearest-neighbour class boundaries can be ambiguous. Together, the plots suggest the representation captures image similarity more strongly than the ten class labels."))
    story.append(PageBreak())

    story.append(h2("Probe trials and Table 1.3 - Validation and final TEST results"))
    probe_ids = [f"probe_{family}_t{i}" for family in ("linear", "mlp") for i in range(1, 9)]
    probe_rows = [["Probe run", "VAL accuracy", "VAL macro-F1", "Seconds"]]
    for rid in probe_ids:
        rec = read_run(rid)
        met = val_metrics(rec)
        probe_rows.append([rid.replace("probe_", ""), f"{met.get('accuracy', 0):.4f}", f"{met.get('macro_f1', 0):.4f}", fmt_seconds(duration_seconds(rec))])
    story.append(basic_table(probe_rows, [130, 82, 90, width - 302], font_size=7))
    story.append(body("<b>Interpretation and prediction.</b> The linear probe reached 0.404 validation accuracy and 0.403 macro-F1 (trial 7). The MLP reached 0.446 and 0.446 (trial 5). Both fell within Member 3's predicted accuracy ranges, and the MLP exceeded the linear probe by 4.1 points in accuracy, as predicted. Radio telescope was the easiest class for both probes, matching the prediction. Boa constrictor was the hardest class for the MLP, but Chihuahua was hardest for the linear probe. The frozen representation supports useful classification, but leaves a large gap to the trained image classifiers."))
    story.append(image_pair(("probe_linear_t7_val_confusion.png", "Figure 11. Linear probe VAL confusion matrix."), ("probe_mlp_t5_val_confusion.png", "Figure 12. MLP probe VAL confusion matrix."), styles, width))
    story.append(body("<b>Figure interpretation.</b> Both probes confuse visually similar animal categories; the MLP improves the overall distribution of predictions but does not remove class overlap."))

    test_supervised = json.loads((ROOT / "results" / "test" / "supervised_t07_h512_test.json").read_text(encoding="utf-8"))
    test_finetune = json.loads((ROOT / "results" / "test" / "finetune_t03_lr1e-3_test.json").read_text(encoding="utf-8"))
    model_rows = [["Model", "Selected run", "VAL acc", "VAL macro-F1", "TEST acc", "TEST macro-F1", "Total params", "Train s"]]
    candidates = [
        ("Linear probe", "probe_linear_t7", 1439818, None),
        ("MLP probe", "probe_mlp_t5", 1573962, None),
        ("Supervised encoder", "supervised_t07_h512", None, test_supervised),
        ("Fine-tuned encoder", "finetune_t03_lr1e-3", None, test_finetune),
        ("ResNet-type", "pending", None, None),
    ]
    for label, rid, params, test_record in candidates:
        if rid == "pending":
            model_rows.append([label, "not run", "pending", "pending", "n/a", "n/a", "2,802,410*", "n/a"])
            continue
        rec = read_run(rid)
        met = val_metrics(rec)
        if params is None:
            params = rec.get("experiment_metadata", {}).get("total_params", "n/a")
        tm = test_record.get("metrics_test", {}) if test_record else {}
        model_rows.append([
            label, rid, f"{met.get('accuracy', 0):.4f}", f"{met.get('macro_f1', 0):.4f}",
            f"{tm['accuracy']:.4f}" if "accuracy" in tm else "not evaluated",
            f"{tm['macro_f1']:.4f}" if "macro_f1" in tm else "not evaluated",
            f"{int(params):,}" if isinstance(params, (int, float)) else str(params),
            fmt_seconds(duration_seconds(rec)),
        ])
    story.append(h2("Table 1.3 - Selected classifier results"))
    story.append(basic_table(model_rows, [82, 95, 48, 59, 48, 62, 62, width - 456], font_size=6.5))
    story.append(body("<b>Interpretation and prediction.</b> At 100% labels, the supervised classifier reached VAL macro-F1 0.686 versus 0.667 for fine-tuning; this reverses the expected direction but remains within the predicted 3-point margin. On the single final TEST evaluation, the supervised model scored 0.644 macro-F1 versus 0.621 for fine-tuning. The probes were not included in these TEST evaluations. Member 5 predicted that learning rate 1e-3 would outperform 3e-4 and 3e-3 for ResNet; this comparison is pending because the runs have not been performed. *The ResNet parameter count is derived from the implemented architecture and awaits confirmation in a run record."))
    story.append(image_pair(("supervised_t07_h512_test_confusion.png", "Figure 13. Supervised winner TEST confusion matrix (n=500)."), ("finetune_t03_lr1e-3_test_confusion.png", "Figure 14. Fine-tuned winner TEST confusion matrix (n=500)."), styles, width))
    story.append(body("<b>Figure interpretation.</b> For the VAL-selected supervised winner, agama and horned viper are the largest two-way confusion (18 combined errors). The fine-tuned winner has the same most-confused pair (14 combined errors). These TEST observations are descriptive only and were not used to select the models."))
    story.append(h2("Table 1.4 - Label efficiency at 10% labels"))
    seed_rows = [["Model", "Seed", "VAL accuracy", "VAL macro-F1"]]
    for family, label in (("supervised", "Supervised"), ("finetune", "Fine-tuned")):
        vals = {"accuracy": [], "macro_f1": []}
        for seed in (42, 123, 456):
            rid = f"{family}_10pct_s{seed}"
            met = val_metrics(read_run(rid))
            vals["accuracy"].append(float(met["accuracy"]))
            vals["macro_f1"].append(float(met["macro_f1"]))
            seed_rows.append([label, seed, f"{met['accuracy']:.4f}", f"{met['macro_f1']:.4f}"])
        seed_rows.append([
            f"{label} mean +/- SD", "n=3",
            f"{statistics.mean(vals['accuracy']):.4f} +/- {statistics.stdev(vals['accuracy']):.4f}",
            f"{statistics.mean(vals['macro_f1']):.4f} +/- {statistics.stdev(vals['macro_f1']):.4f}",
        ])
    story.append(basic_table(seed_rows, [110, 50, 130, width - 290], font_size=7.4))
    story.append(body("<b>Interpretation and prediction.</b> Fine-tuning's mean macro-F1 is 0.4077 versus 0.3829 for supervised training, a 0.0248 gap. The larger sample SD is 0.0438, so the gap does not clear the project's seed-spread criterion. The observed direction matches Member 4's prediction, but the evidence is not strong enough to claim a reliable advantage."))
    story.append(h2("One-time TEST results for the six seed runs"))
    test_seed_rows = [["Run", "Seed", "TEST accuracy", "TEST macro-F1"]]
    for family in ("supervised", "finetune"):
        for seed in (42, 123, 456):
            rid = f"{family}_10pct_s{seed}"
            test_path = ROOT / "results" / "final_eval" / f"{rid}_final_eval.json"
            test_record = json.loads(test_path.read_text(encoding="utf-8"))
            test_metrics = test_record["test"]
            test_seed_rows.append([rid, seed, f"{test_metrics['accuracy']:.4f}", f"{test_metrics['macro_f1']:.4f}"])
    story.append(basic_table(test_seed_rows, [190, 55, 100, width - 345], font_size=7.1))
    story.append(body("<b>Interpretation.</b> Each final seed model was evaluated once on the same 500-image TEST set after the 10% settings were fixed. These values describe final-model generalization; they were not used to choose the models or settings."))
    story.append(h2("All 100%-label classifier trials"))
    classifier_ids = RUN_GROUPS["Member 4"][:16]
    trial_rows = [["Run", "VAL acc", "VAL macro-F1", "Seconds", "Status"]]
    for rid in classifier_ids:
        rec = read_run(rid)
        met = val_metrics(rec)
        trial_rows.append([rid, f"{met.get('accuracy', 0):.4f}", f"{met.get('macro_f1', 0):.4f}", fmt_seconds(duration_seconds(rec)), rec.get("status", "")])
    story.append(metrics_table(classifier_ids, trial_rows[0], lambda rid: next(row for row in trial_rows[1:] if row[0] == rid), [150, 63, 75, 59, width - 347]))
    story.append(body("<b>Interpretation.</b> The selected runs are the highest VAL macro-F1 trial within each model family. All 16 trials are retained in this table; no run is omitted from the reported search."))
    story.append(PageBreak())

    # 7. Discussion, contribution report, AI disclosure.
    story.append(h1("7. Discussion"))
    story.append(body("The VAE learned an active 256-dimensional representation with improved validation negative ELBO over the default, but probe results remained moderate. A nonlinear head helped: MLP macro-F1 exceeded linear macro-F1 by about 4.3 points. Fine-tuning did not improve the 100%-label result over the supervised baseline, and its 10%-label advantage is inconclusive under seed variation. The supervised model also had the higher final TEST score among the two evaluated finalists."))
    story.append(body("Quality versus cost differs by model family. The selected VAE took 138 seconds and used about 1.64 GB peak GPU memory for 3.93 million parameters. The selected supervised classifier had 1.57 million parameters and took 259 seconds; the fine-tuned classifier had 1.44 million parameters and took 237 seconds. Probes took roughly 10 to 20 seconds per trial and train only a small head, but their scores were lower. The shared run records currently sum to 1.78 hours, excluding pending M5 work."))
    story.append(body("Limitations: the VAE and probe studies used one seed; the 10%-label study has only three seeds; the dataset is restricted to ten classes and 64x64 resolution; TEST has 500 images; the pretrained reference results are not in the current run records; and the GPU model is missing from 22 classifier run records. The real-data framework smoke record and ResNet trials are not in this checkout. Therefore this document remains a draft."))
    story.append(h1("8. Contribution report"))
    commit_rows, weekly, weeks = git_contributions()
    story.append(body("Commit counts are from non-merge commits on branch Milestone1, grouped by the five repository author emails mapped to the project roles. They are a repository activity measure, not a measure of effort or quality."))
    story.append(basic_table(commit_rows, [57, width - 177, 54, 66], font_size=7.1))
    story.append(Spacer(1, 5))
    story.append(WeeklyCommitChart(weekly, weeks))
    story.append(body("<b>Chart interpretation.</b> Commit activity rises around the M1 integration period in early December. The chart excludes merge commits and should be read alongside the task ownership statements below."))
    for member, role in MEMBERS.items():
        descriptions = {
            "Member 1": "prepared the ten-class subset, split/index files, dataset loader, and data documentation.",
            "Member 2": "built and trained the convolutional VAE, selected vae_z256, documented posterior-collapse analysis, and supplied checkpoints and figures.",
            "Member 3": "implemented latent analysis and linear/MLP probes, generated projections and confusion figures, and provided Table 1.3 support.",
            "Member 4": "implemented supervised and fine-tuned encoder classifiers, ran the eight-trial searches and six 10%-label seeds, and completed final TEST evaluations.",
            "Member 5": "implemented the shared trainer, run-record/checkpoint/optimizer tools, table support, and ResNet-type starter. The three ResNet trial records and real-data smoke record remain pending in this checkout.",
        }
        story.append(Paragraph(f"<b>{member} - {role}.</b> {descriptions[member]}", styles["Small"]))

    story.append(h1("9. AI-tool disclosure"))
    story.append(body("Codex (GPT) assisted with repository inspection, run-record auditing, drafting the ResNet runner/configuration, and preparing this report draft. The numerical results and figures in this report come from the project's saved run records and artifacts; no experimental metrics were generated by an AI tool. Claude was used by Member 3 to help formulate the probe prediction ranges, as disclosed in results/predictions_probes.md. Add any other AI-tool use by team members before submitting the final report."))
    story.append(h2("Sources and reproducibility files"))
    for ref in [
        "configs/dataset.yaml; src/data/build_subset.py; results/docs/member4_m1_classifiers.md",
        "results/docs/vae_design.md; results/docs/vae_architecture.md; results/tables/table_1_2_vae_settings.csv",
        "results/predictions.md; results/predictions_probes.md; results/runs/*.json; results/test/*.json",
        "CI Project's Roles and Timeline.pdf; Team T42 - Assignment Card.pdf",
    ]:
        story.append(Paragraph("- " + ref, styles["Small"]))
    return story


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    styles = pdf_styles()
    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4, rightMargin=15 * mm, leftMargin=15 * mm,
        topMargin=22 * mm, bottomMargin=19 * mm,
        title="CSE473 Team T42 Milestone 1 Report - Working Draft",
        author="Team T42",
        subject="Evidence-based report generated from the current Milestone 1 repository records",
    )
    story = build_story(styles, doc)
    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
