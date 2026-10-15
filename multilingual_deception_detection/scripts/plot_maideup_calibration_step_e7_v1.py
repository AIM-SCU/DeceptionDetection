#!/usr/bin/env python3
"""Render E7 top-label ECE figures exclusively from frozen E6 display rows."""

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from plot_maideup_heatmap_step4_v1 import Canvas, BACKEND_LABELS, contrast

ROOT = Path(__file__).resolve().parents[1]
E6 = ROOT / "data/evaluation/maideup_calibration_step_e6_v1"
OUT = ROOT / "data/evaluation/maideup_calibration_step_e7_v1"
FIGURES = OUT / "figures"
REVIEW = OUT / "review"
PREFIX = "maideup_calibration_step_e7_"
DISPLAY = E6 / "maideup_calibration_step_e6_native_display_metrics_v1.csv.gz"
RELIABILITY = E6 / "maideup_calibration_step_e6_reliability_source_v1.csv.gz"
CONTRACT = E6 / "maideup_calibration_step_e6_display_contract_v1.json"
E6_MANIFEST = E6 / "maideup_calibration_step_e6_manifest_v1.json"
E6_VALIDATION = E6 / "maideup_calibration_step_e6_validation_v1.json"
E6_CHECKSUMS = E6 / "maideup_calibration_step_e6_checksums.sha256"
CONDITIONS = ("ZS_CONFIDENCE", "FS_CONFIDENCE")
PANELS = ("SEEN", "LOGO", "CROSS_MATRIX")
COLORMAP_NAME = "viridis_5_anchor_linear_rgb_v1"
COLORMAP_RGB_ANCHORS = ((68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37))
MANIFEST_FIELDS = ["figure_id", "figure_type", "condition", "regime", "language", "analysis_namespace",
                   "metric", "source_table", "source_row_count", "plotted_point_count", "source_metric_cell_ids_hash",
                   "backend_order", "language_order", "axis_semantics", "vmin", "vmax", "colormap",
                   "annotation_precision", "selection_policy_id", "source_cell_ids", "bin_source_hash",
                   "bin_counts_by_id",
                   "png_path", "png_sha256", "pdf_path", "pdf_sha256", "width_px", "height_px"]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(path, expected):
    if not path.is_file() or sha(path) != expected:
        raise ValueError(f"E6 input hash differs: {path}")


def gate_inputs():
    manifest = json.loads(E6_MANIFEST.read_text())
    validation = json.loads(E6_VALIDATION.read_text())
    if manifest["status"] != "PASS" or validation["status"] != "PASS" or not all(validation["checks"].values()):
        raise ValueError("E6 status is not PASS")
    for line in E6_CHECKSUMS.read_text().splitlines():
        digest, relative = line.split("  ", 1)
        check(ROOT / relative, digest)
    for info in manifest["outputs"]:
        check(ROOT / info["path"], info["sha256"])
    required = {DISPLAY.relative_to(ROOT).as_posix(), RELIABILITY.relative_to(ROOT).as_posix(),
                CONTRACT.relative_to(ROOT).as_posix(), E6_VALIDATION.relative_to(ROOT).as_posix()}
    if not required.issubset({x["path"] for x in manifest["outputs"]}):
        raise ValueError("E6 manifest lacks a governing figure input")
    contract = json.loads(CONTRACT.read_text())
    if contract["primary_namespace"] != "PROTOCOL_NATIVE" or contract["metric"] != "TOP_LABEL_ECE":
        raise ValueError("E6 display contract changed")
    return contract


def read_csv_gz(path):
    with gzip.open(path, "rt", newline="") as f:
        yield from csv.DictReader(f)


def cmap(value):
    if not 0 <= value <= 1:
        raise ValueError(f"ECE outside frozen color scale: {value}")
    position = value * (len(COLORMAP_RGB_ANCHORS) - 1)
    lower = min(int(position), len(COLORMAP_RGB_ANCHORS) - 2)
    fraction = position - lower
    return tuple(round(COLORMAP_RGB_ANCHORS[lower][k] * (1 - fraction) +
                       COLORMAP_RGB_ANCHORS[lower + 1][k] * fraction) for k in range(3))


class QACanvas(Canvas):
    """Record text and geometry before export for deterministic structural QA."""

    def __init__(self, width, height):
        super().__init__(width, height)
        self.text_objects = []
        self.markers = []
        self.lines = []
        self.vertical_objects = []

    def text(self, x, y, value, size=12, fill=(30, 41, 54), bold=False, align="left"):
        font = self.font(size, bold)
        for line_number, line in enumerate(value.split("\n")):
            yy = y + line_number * (size + 3)
            box = self.draw.textbbox((0, 0), line, font=font)
            width = (box[2] - box[0]) / 2
            xx = x - width / 2 if align == "center" else x - width if align == "right" else x
            if xx < -2 or xx + width > self.width + 2 or yy < -2 or yy + size + 4 > self.height + 2:
                raise ValueError(f"text clipping: {value!r} at {(x, y)} on {(self.width, self.height)}")
            self.text_objects.append({"text": line, "x": xx, "y": yy, "width": width, "size": size})
        super().text(x, y, value, size=size, fill=fill, bold=bold, align=align)

    def line(self, x1, y1, x2, y2, rgb=(60, 70, 82), width=1.5):
        if min(x1, x2) < 0 or max(x1, x2) > self.width or min(y1, y2) < 0 or max(y1, y2) > self.height:
            raise ValueError("line outside canvas")
        self.draw.line((round(x1 * 2), round(y1 * 2), round(x2 * 2), round(y2 * 2)),
                       fill=rgb, width=max(1, round(width * 2)))
        self.ops.append(f"{self.rgb(rgb)} RG {width:.3f} w {x1:.3f} {self.height-y1:.3f} m "
                        f"{x2:.3f} {self.height-y2:.3f} l S")
        self.lines.append((x1, y1, x2, y2))

    def vertical_text(self, x, center_y, value, size=15, fill=(30, 41, 54)):
        font = self.font(size)
        box = self.draw.textbbox((0, 0), value, font=font)
        text_width = (box[2] - box[0]) / 2
        if x - (size + 5) / 2 < 0 or x + (size + 5) / 2 > self.width or center_y - text_width / 2 < 0 or center_y + text_width / 2 > self.height:
            raise ValueError(f"vertical text clipping: {value!r}")
        self.vertical_objects.append(value)
        super().vertical_text(x, center_y, value, size=size, fill=fill)

    def marker(self, x, y, rgb=(28, 90, 170), size=7):
        self.rect(x - size / 2, y - size / 2, size, size, rgb, stroke=(255, 255, 255), stroke_width=0.6)
        self.markers.append((x, y))


def render_heatmap(condition, panel, language, matrix, backends, languages, decimals, vmin, vmax, png, pdf):
    cross = panel == "CROSS_MATRIX"
    nrows = 8 if cross else 10
    cell_w, cell_h = 82, (70 if cross else 58)
    left, top = (245 if cross else 163), 96
    plot_w, plot_h = cell_w * 8, cell_h * nrows
    canvas = QACanvas(left + plot_w + 115, top + plot_h + 155)
    label_condition = "ZS Confidence" if condition == "ZS_CONFIDENCE" else "FS Confidence"
    panel_label = "Cross" if cross else "LOGO" if panel == "LOGO" else "Seen"
    title = f"{label_condition} | {panel_label}" + (f" | {language}" if cross else "") + " | Top-label ECE"
    canvas.text(canvas.width / 2, 28, title, size=21, bold=True, align="center")
    annotation_objects = []
    value_objects = []
    annotation_start = len(canvas.text_objects)
    for i in range(nrows):
        for j in range(8):
            row = matrix[i][j]
            value = float(row["ece_top_label"])
            if not vmin <= value <= vmax:
                raise ValueError("plot value outside contract scale")
            rgb = cmap((value - vmin) / (vmax - vmin))
            x, y = left + j * cell_w, top + i * cell_h
            canvas.rect(x, y, cell_w, cell_h, rgb, stroke=(245, 247, 250))
            annotation = format(value, f".{decimals}f")
            canvas.text(x + cell_w / 2, y + cell_h / 2 - 10, annotation, size=15,
                        fill=contrast(rgb), bold=True, align="center")
            annotation_objects.append(annotation)
            value_objects.append(value)
    annotation_end = len(canvas.text_objects)
    for i, label in enumerate(BACKEND_LABELS if cross else languages):
        canvas.text(left - 15, top + i * cell_h + cell_h / 2 - 8, label, size=13, align="right")
    for j, label in enumerate(BACKEND_LABELS):
        canvas.text(left + j * cell_w + cell_w / 2, top + plot_h + 11, label, size=12, align="center")
    xlabel = "Judge backend"
    ylabel = ("Evaluated / generated backend" if condition == "ZS_CONFIDENCE"
              else "Demonstration source generator") if cross else "Language"
    canvas.text(left + plot_w / 2, top + plot_h + 76, xlabel, size=16, align="center")
    canvas.vertical_text(33, top + plot_h / 2, ylabel, size=15)
    bar_x = left + plot_w + 28
    for segment in range(100):
        y = top + plot_h * segment / 100
        value = 1 - segment / 99
        canvas.rect(bar_x, y, 19, plot_h / 100 + 0.5, cmap(value))
    for value in (1.0, 0.75, 0.5, 0.25, 0.0):
        canvas.text(bar_x + 26, top + plot_h * (1 - value) - 7, f"{value:.2f}", size=11)
    canvas.text(bar_x + 9, top - 27, "Top-label ECE", size=12, bold=True, align="center")
    expected_annotations = [format(float(row["ece_top_label"]), f".{decimals}f") for line in matrix for row in line]
    if annotation_objects != expected_annotations or len(annotation_objects) != nrows * 8:
        raise ValueError("annotation trace differs")
    if [t["text"] for t in canvas.text_objects[annotation_start:annotation_end]] != expected_annotations:
        raise ValueError("annotation text objects differ before export")
    if not any(t["text"] == title for t in canvas.text_objects):
        raise ValueError("title object missing")
    if not any(t["text"] == xlabel for t in canvas.text_objects):
        raise ValueError("x-axis object missing")
    if ylabel not in canvas.vertical_objects:
        raise ValueError("y-axis object missing")
    text_counts = Counter(t["text"] for t in canvas.text_objects)
    expected_row_labels = BACKEND_LABELS if cross else languages
    for label in expected_row_labels:
        for line in label.split("\n"):
            if text_counts[line] < 1:
                raise ValueError(f"row axis label missing: {label}")
    for label in BACKEND_LABELS:
        for line in label.split("\n"):
            if text_counts[line] < (2 if cross else 1):
                raise ValueError(f"backend axis label missing: {label}")
    if text_counts["Top-label ECE"] < 1:
        raise ValueError("colorbar label missing")
    canvas.image.save(png, format="PNG", optimize=True)
    canvas.save_pdf(pdf)
    return {"title": title, "xlabel": xlabel, "ylabel": ylabel, "annotation_count": len(annotation_objects),
            "plotted_values": value_objects, "width_px": canvas.width * 2, "height_px": canvas.height * 2,
            "text_object_count": len(canvas.text_objects), "colorbar_present": True}


def render_reliability(role, bins, backends, decimals, png, pdf):
    canvas = QACanvas(900, 780)
    condition = "ZS Confidence" if role["condition"] == "ZS_CONFIDENCE" else "FS Confidence"
    title = f"{condition} | {role['regime'].title()} | {role['language']} | Top-label reliability"
    canvas.text(canvas.width / 2, 27, title, size=20, bold=True, align="center")
    left, top, plot_w, plot_h = 115, 95, 625, 510
    canvas.rect(left, top, plot_w, plot_h, (250, 251, 253), stroke=(100, 110, 122))
    def xy(confidence, accuracy):
        return left + (confidence - 0.5) / 0.5 * plot_w, top + (1 - accuracy) * plot_h
    for value in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = top + (1 - value) * plot_h
        canvas.line(left, y, left + plot_w, y, (225, 230, 235), 0.8)
        canvas.text(left - 12, y - 7, f"{value:.2f}", size=12, align="right")
    for value in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        x = xy(value, 0)[0]
        canvas.line(x, top, x, top + plot_h, (225, 230, 235), 0.8)
        canvas.text(x, top + plot_h + 11, f"{value:.2f}", size=12, align="center")
    x1, y1 = xy(0.5, 0.5)
    x2, y2 = xy(1.0, 1.0)
    canvas.line(x1, y1, x2, y2, (115, 120, 130), 2)
    points = []
    for row in bins:
        if int(row["n_bin"]) == 0:
            if row["mean_confidence"] or row["accuracy"]:
                raise ValueError("empty E6 reliability bin invented a point")
            continue
        mean, accuracy = float(row["mean_confidence"]), float(row["accuracy"])
        if not 0.5 <= mean <= 1 or not 0 <= accuracy <= 1:
            raise ValueError("E6 reliability point outside axes")
        x, y = xy(mean, accuracy)
        canvas.marker(x, y, (31, 106, 171), size=9)
        points.append({"bin_id": row["bin_id"], "n_bin": row["n_bin"],
                       "mean_confidence": row["mean_confidence"], "accuracy": row["accuracy"],
                       "x": x, "y": y})
    canvas.text(left + plot_w / 2, top + plot_h + 69, "Mean top-label confidence", size=16, align="center")
    canvas.vertical_text(27, top + plot_h / 2, "Empirical prediction accuracy", size=15)
    canvas.text(left, top + plot_h + 105, "Squares: nonempty frozen bins; gray line: y = x", size=12)
    canvas.text(left, top + plot_h + 125, "Bin counts and IDs are recorded in the figure manifest.", size=12)
    if len(canvas.markers) != len(points) or len(bins) != 10 or not any(t["text"] == title for t in canvas.text_objects):
        raise ValueError("reliability plot structural QA differs")
    canvas.image.save(png, format="PNG", optimize=True)
    canvas.save_pdf(pdf)
    return {"title": title, "point_count": len(points), "points": points,
            "width_px": canvas.width * 2, "height_px": canvas.height * 2,
            "reference_line_present": True}


def figure_record(figure_id, figure_type, condition, regime, language, source_table, source_rows,
                  source_cell_ids, axes, contract, png, pdf, selection_policy_id="", bin_source_hash="",
                  plotted_point_count="", bin_counts_by_id=""):
    source_ids_hash = hashlib.sha256(("\n".join(source_cell_ids) + "\n").encode()).hexdigest()
    with Image.open(png) as image:
        image.verify()
    with Image.open(png) as image:
        dimensions = image.size
    pdf_data = pdf.read_bytes()
    if not pdf_data.startswith(b"%PDF-1.4") or b"startxref" not in pdf_data or not pdf_data.rstrip().endswith(b"%%EOF"):
        raise ValueError(f"PDF physical render differs: {pdf}")
    try:
        xref_offset = int(pdf_data.rsplit(b"startxref\n", 1)[1].splitlines()[0])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"PDF xref offset malformed: {pdf}") from exc
    if (pdf_data[xref_offset:xref_offset + 9] != b"xref\n0 7\n" or
        pdf_data.count(b"endobj") != 6 or pdf_data.count(b"endstream") != 1 or
        f"/MediaBox [0 0 {dimensions[0] // 2} {dimensions[1] // 2}]".encode() not in pdf_data):
        raise ValueError(f"PDF page structure differs: {pdf}")
    return {"figure_id": figure_id, "figure_type": figure_type, "condition": condition,
            "regime": regime, "language": language, "analysis_namespace": "PROTOCOL_NATIVE",
            "metric": "TOP_LABEL_ECE" if figure_type == "PRIMARY_HEATMAP" else "TOP_LABEL_RELIABILITY",
            "source_table": source_table.relative_to(ROOT).as_posix(), "source_row_count": len(source_rows),
            "plotted_point_count": plotted_point_count, "source_metric_cell_ids_hash": source_ids_hash,
            "backend_order": json.dumps(contract["backend_order"]), "language_order": json.dumps(contract["language_order"]),
            "axis_semantics": json.dumps(axes, sort_keys=True), "vmin": contract["ece_scale"]["vmin"],
            "vmax": contract["ece_scale"]["vmax"], "colormap": COLORMAP_NAME,
            "annotation_precision": contract["annotation_decimal_places"] if figure_type == "PRIMARY_HEATMAP" else "",
            "selection_policy_id": selection_policy_id, "source_cell_ids": json.dumps(source_cell_ids),
            "bin_source_hash": bin_source_hash, "bin_counts_by_id": bin_counts_by_id,
            "png_path": png.relative_to(OUT).as_posix(), "png_sha256": sha(png),
            "pdf_path": pdf.relative_to(OUT).as_posix(), "pdf_sha256": sha(pdf),
            "width_px": dimensions[0], "height_px": dimensions[1]}


def review_sheets(primary_records):
    sheets = []
    for condition in CONDITIONS:
        subset = [r for r in primary_records if r["condition"] == condition]
        groups = [subset[:2], subset[2:7], subset[7:12]]
        for index, group in enumerate(groups, 1):
            cols = 2 if len(group) == 2 else 3
            rows = 1 if len(group) == 2 else 2
            tile_w, tile_h = 1100, 1050
            sheet = Image.new("RGB", (cols * tile_w, rows * tile_h + 70), "white")
            draw = ImageDraw.Draw(sheet)
            font = ImageFont.truetype("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf", 30)
            heading = f"{condition} | ECE figure review | sheet {index} of 3"
            draw.text((30, 18), heading, font=font, fill=(30, 41, 54))
            for position, record in enumerate(group):
                with Image.open(OUT / record["png_path"]) as original:
                    thumbnail = original.copy()
                thumbnail.thumbnail((tile_w - 30, tile_h - 25), Image.Resampling.LANCZOS)
                col, row = position % cols, position // cols
                x = col * tile_w + (tile_w - thumbnail.width) // 2
                y = 70 + row * tile_h + (tile_h - thumbnail.height) // 2
                sheet.paste(thumbnail, (x, y))
            name = f"{condition.lower()}_primary_heatmap_review_sheet_{index}.png"
            path = REVIEW / name
            sheet.save(path, format="PNG", optimize=True)
            with Image.open(path) as check_image:
                check_image.verify()
            sheets.append({"condition": condition, "sheet_index": index,
                           "figure_ids": [x["figure_id"] for x in group],
                           "path": path.relative_to(OUT).as_posix(), "sha256": sha(path)})
    if len(sheets) != 6 or sorted(x for s in sheets for x in s["figure_ids"]) != sorted(x["figure_id"] for x in primary_records):
        raise ValueError("contact-sheet primary figure coverage differs")
    return sheets


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise ValueError(f"E7 package already exists: {OUT}")
    contract = gate_inputs()
    backends, languages = contract["backend_order"], contract["language_order"]
    decimals = int(contract["annotation_decimal_places"])
    vmin, vmax = contract["ece_scale"]["vmin"], contract["ece_scale"]["vmax"]
    if len(backends) != 8 or len(languages) != 10 or decimals != 2 or (vmin, vmax) != (0, 1):
        raise ValueError("E6 figure geometry or frozen scale differs")
    display_rows = list(read_csv_gz(DISPLAY))
    reliability_rows = list(read_csv_gz(RELIABILITY))
    if len(display_rows) != 1600 or len(reliability_rows) != 14400:
        raise ValueError("E6 figure source row count differs")
    by_figure = defaultdict(list)
    display_keys = set()
    seen = {}
    for row in display_rows:
        key = (row["condition"], row["panel"], row["language"], row["display_row_backend"], row["display_col_backend"])
        if key in display_keys or row["condition"] not in CONDITIONS or row["panel"] not in PANELS:
            raise ValueError(f"duplicate or unauthorized E6 display row: {key}")
        display_keys.add(key)
        if row["language"] not in languages or row["display_col_backend"] not in backends:
            raise ValueError(f"E6 axis identifier differs: {key}")
        if int(row["language_index"]) != languages.index(row["language"]) or int(row["col_backend_index"]) != backends.index(row["display_col_backend"]):
            raise ValueError(f"E6 axis order differs: {key}")
        if row["panel"] == "CROSS_MATRIX":
            if row["display_row_backend"] not in backends or int(row["row_backend_index"]) != backends.index(row["display_row_backend"]):
                raise ValueError(f"Cross row axis order differs: {key}")
            expected_source = "SEEN" if row["display_row_backend"] == row["display_col_backend"] else "CROSS"
            if row["source_regime"] != expected_source:
                raise ValueError(f"E6 Cross provenance differs: {key}")
        elif row["display_row_backend"] or row["row_backend_index"] or row["source_regime"] != row["panel"]:
            raise ValueError(f"E6 Seen/LOGO axis role differs: {key}")
        if row["panel"] == "SEEN":
            seen[(row["condition"], row["language"], row["display_col_backend"])] = row
        by_figure[(row["condition"], row["panel"], row["language"] if row["panel"] == "CROSS_MATRIX" else "")].append(row)
    if len(display_keys) != 1600 or len(by_figure) != 24 or len(seen) != 160:
        raise ValueError("E6 display universe differs")
    by_reliability = defaultdict(list)
    for row in reliability_rows:
        by_reliability[row["source_metric_cell_id"]].append(row)
    policy = contract["reliability_diagram_policy"]
    roles = policy["fixed_example_roles_if_examples_are_requested"]
    if len(roles) != 6 or len({x["source_metric_cell_id"] for x in roles}) != 6:
        raise ValueError("E6 prospective reliability selection differs")
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir()
    REVIEW.mkdir()
    records, primary, consumed = [], [], Counter()
    provenance = Counter()
    annotation_total = 0
    for condition in CONDITIONS:
        for panel in PANELS:
            for language in (languages if panel == "CROSS_MATRIX" else ("",)):
                key = (condition, panel, language)
                rows = by_figure[key]
                nrows = 8 if panel == "CROSS_MATRIX" else 10
                if len(rows) != nrows * 8:
                    raise ValueError(f"heatmap row count differs: {key}")
                matrix = [[None for _ in backends] for _ in range(nrows)]
                for row in rows:
                    i = int(row["row_backend_index"]) if panel == "CROSS_MATRIX" else int(row["language_index"])
                    j = int(row["col_backend_index"])
                    if matrix[i][j] is not None:
                        raise ValueError(f"duplicate plotted coordinate: {key},{i},{j}")
                    if panel == "CROSS_MATRIX":
                        source = "SEEN" if i == j else "CROSS"
                        if row["source_regime"] != source:
                            raise ValueError(f"Cross plotted provenance differs: {key},{i},{j}")
                        provenance[source] += 1
                        if i == j:
                            seen_row = seen[(condition, language, row["display_col_backend"])]
                            if row["source_metric_cell_id"] != seen_row["source_metric_cell_id"] or row["ece_top_label"] != seen_row["ece_top_label"]:
                                raise ValueError(f"Cross diagonal does not copy E6 Seen: {key},{i},{j}")
                    matrix[i][j] = row
                    consumed[(row["condition"], row["panel"], row["language"], row["display_row_backend"], row["display_col_backend"])] += 1
                if any(x is None for line in matrix for x in line):
                    raise ValueError(f"missing plotted display cell: {key}")
                stem = f"{condition.lower()}_ece_{'cross_' + language.lower() if panel == 'CROSS_MATRIX' else panel.lower()}"
                png, pdf = FIGURES / f"{stem}.png", FIGURES / f"{stem}.pdf"
                qa = render_heatmap(condition, panel, language, matrix, backends, languages, decimals, vmin, vmax, png, pdf)
                if qa["annotation_count"] != len(rows) or qa["plotted_values"] != [float(x["ece_top_label"]) for line in matrix for x in line]:
                    raise ValueError(f"numeric figure or annotation trace differs: {key}")
                annotation_total += qa["annotation_count"]
                axes = {"x": "Judge backend", "y": qa["ylabel"]}
                ordered_rows = [x for line in matrix for x in line]
                record = figure_record(stem, "PRIMARY_HEATMAP", condition, panel, language, DISPLAY, ordered_rows,
                                       [x["source_metric_cell_id"] for x in ordered_rows], axes, contract, png, pdf)
                if (record["width_px"], record["height_px"]) != (qa["width_px"], qa["height_px"]):
                    raise ValueError(f"rendered PNG geometry differs: {stem}")
                records.append(record)
                primary.append(record)
                print(f"Rendered {stem}", flush=True)
    if len(primary) != 24 or set(consumed) != display_keys or set(consumed.values()) != {1} or annotation_total != 1600:
        raise ValueError("primary figure coverage differs")
    if provenance != {"SEEN": 160, "CROSS": 1120}:
        raise ValueError("primary Cross provenance count differs")
    reliability_point_count = 0
    for role in roles:
        cid = role["source_metric_cell_id"]
        bins = sorted(by_reliability[cid], key=lambda x: int(x["bin_id"]))
        if len(bins) != 10 or [int(x["bin_id"]) for x in bins] != list(range(10)):
            raise ValueError(f"selected E6 reliability bins missing: {cid}")
        if any(x["condition"] != role["condition"] or x["regime"] != role["regime"] or
               x["language"] != role["language"] or x["cell_row_backend"] != role["cell_row_backend"] or
               x["cell_col_backend"] != role["cell_col_backend"] or x["analysis_namespace"] != "PROTOCOL_NATIVE" for x in bins):
            raise ValueError(f"selected E6 reliability identity differs: {cid}")
        stem = f"{role['condition'].lower()}_ece_reliability_{role['regime'].lower()}_{role['language'].lower()}_{role['cell_row_backend'] or 'none'}_{role['cell_col_backend']}"
        png, pdf = FIGURES / f"{stem}.png", FIGURES / f"{stem}.pdf"
        qa = render_reliability(role, bins, backends, decimals, png, pdf)
        expected_points = [{"bin_id": x["bin_id"], "n_bin": x["n_bin"],
                            "mean_confidence": x["mean_confidence"], "accuracy": x["accuracy"]}
                           for x in bins if int(x["n_bin"]) > 0]
        if [{k: point[k] for k in ("bin_id", "n_bin", "mean_confidence", "accuracy")} for point in qa["points"]] != expected_points:
            raise ValueError(f"reliability plotted point differs from E6: {cid}")
        reliability_point_count += len(expected_points)
        bin_hash = hashlib.sha256(("\n".join(json.dumps([x["bin_id"], x["n_bin"], x["mean_confidence"], x["accuracy"]], separators=(",", ":")) for x in bins) + "\n").encode()).hexdigest()
        record = figure_record(stem, "RELIABILITY_DIAGRAM", role["condition"], role["regime"], role["language"],
                               RELIABILITY, bins, [cid], {"x": "Mean top-label confidence", "y": "Empirical prediction accuracy"},
                               contract, png, pdf, selection_policy_id="e6_fixed_example_roles_if_examples_are_requested_v1",
                               bin_source_hash=bin_hash, plotted_point_count=len(expected_points),
                               bin_counts_by_id=json.dumps([{"bin_id": x["bin_id"], "n_bin": x["n_bin"]} for x in bins]))
        if (record["width_px"], record["height_px"]) != (qa["width_px"], qa["height_px"]):
            raise ValueError(f"reliability PNG geometry differs: {stem}")
        records.append(record)
        print(f"Rendered {stem}", flush=True)
    sheets = review_sheets(primary)
    review_path = OUT / f"{PREFIX}review_manifest_v1.json"
    review_path.write_text(json.dumps({"schema_version": "maideup_calibration_step_e7_review_manifest_v1",
                                       "status": "READY_FOR_HUMAN_REVIEW", "sheets": sheets}, indent=2, sort_keys=True) + "\n")
    manifest_path = OUT / f"{PREFIX}figure_manifest_v1.csv"
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader(); writer.writerows(records)
    with manifest_path.open(newline="") as f:
        physical = list(csv.DictReader(f))
    if physical != [{k: str(v) for k, v in x.items()} for x in records]:
        raise ValueError("figure manifest physical readback differs")
    for row in physical:
        check(OUT / row["png_path"], row["png_sha256"])
        check(OUT / row["pdf_path"], row["pdf_sha256"])
    if len(primary) != 24 or len(records) != 30 or len(list(FIGURES.glob("*.png"))) != 30 or len(list(FIGURES.glob("*.pdf"))) != 30:
        raise ValueError("figure physical file count differs")
    checks = ["input_hash_pass", "display_row_coverage_pass", "display_value_trace_pass",
              "annotation_trace_pass", "cross_diagonal_provenance_pass", "cross_offdiagonal_provenance_pass",
              "axis_semantics_pass", "backend_order_pass", "language_order_pass", "color_scale_pass",
              "reliability_selection_policy_pass", "reliability_point_trace_pass", "visual_structure_pass",
              "render_pass", "figure_hash_pass", "physical_readback_pass", "package_checksum_pass"]
    validation = {"schema_version": "maideup_calibration_step_e7_validation_v1", "status": "PASS",
                  "checks": {x: True for x in checks}, "primary_heatmap_count": len(primary),
                  "expected_primary_heatmap_count": 24, "reliability_figure_count": len(roles),
                  "png_count": len(list(FIGURES.glob("*.png"))), "pdf_count": len(list(FIGURES.glob("*.pdf"))),
                  "contact_sheet_count": len(sheets), "used_display_rows": len(consumed),
                  "unused_expected_display_rows": len(display_keys - set(consumed)),
                  "duplicate_plotted_display_keys": sum(x > 1 for x in consumed.values()),
                  "annotation_objects_validated": annotation_total,
                  "cross_diagonal_seen_count": provenance["SEEN"],
                  "cross_offdiagonal_cross_count": provenance["CROSS"],
                  "reliability_points_validated": reliability_point_count,
                  "colormap": COLORMAP_NAME, "color_scale": [vmin, vmax],
                  "metric_recomputed": False, "bins_recomputed": False,
                  "manual_review_status": "PENDING_HUMAN_INSPECTION_OF_CONTACT_SHEETS"}
    validation_path = OUT / f"{PREFIX}validation_v1.json"
    validation_path.write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")
    audit_path = OUT / f"{PREFIX}audit_v1.md"
    audit_path.write_text(f"""# MAIDE-UP calibration Step E7 audit\n\nStatus: **PASS** for automated figure generation and QA. The 24 primary ECE heatmaps use only E6 protocol-native display rows: for each confidence condition, one Seen heatmap, one LOGO heatmap, and ten language-specific Cross matrices. Matched and historical metrics do not enter the primary figures. Six reliability diagrams use exactly the fixed, outcome-independent E6 example cell IDs; each point copies the stored E6 mean confidence, accuracy, bin ID, and count. Empty bins produce no points. No ECE, bin, population, or pooled reliability statistic was recomputed.\n\nEach Cross diagonal copies the E6 Seen display value and each off-diagonal cell copies Cross. ZS Cross rows represent evaluated/generated backend; FS Cross rows represent demonstration-source generator, also the generated-review backend for AI rows. Columns represent judges. All figures use the E6 backend/language order, [0,1] ECE scale, and two-decimal heatmap annotations. The deterministic sequential colormap `{COLORMAP_NAME}` uses RGB anchors `{COLORMAP_RGB_ANCHORS}` for all 24 heatmaps.\n\nAutomated QA checked all 1,600 unrounded plotted values against E6, all 1,600 annotation strings against the frozen display rule, all 160 Seen-sourced Cross diagonals, and all 1,120 Cross-sourced off-diagonal cells. Plot objects were checked for matrix geometry, expected labels/title/colorbar, annotation count, and text bounds before export. All PNGs decode and all PDFs have complete PDF headers, cross-reference trailers, and EOF markers. Figure hashes and physical manifest readback pass. Six grouped contact sheets cover all 24 primary heatmaps for manual inspection.\n\n**Manual review remains pending:** inspect the contact sheets at readable scale before final figure freeze. This stage makes no scientific performance conclusion.\n""")
    metadata_path = OUT / f"{PREFIX}manifest_v1.json"
    output_paths = [manifest_path, validation_path, audit_path, review_path] + sorted(FIGURES.glob("*")) + sorted(REVIEW.glob("*"))
    metadata = {"schema_version": "maideup_calibration_step_e7_manifest_v1", "status": "PASS",
                "input_files": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)}
                                for p in (E6_MANIFEST, E6_CHECKSUMS, DISPLAY, RELIABILITY, CONTRACT, E6_VALIDATION)],
                "colormap": {"name": COLORMAP_NAME, "rgb_anchors": COLORMAP_RGB_ANCHORS},
                "outputs": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for p in output_paths],
                "script": {"path": Path(__file__).relative_to(ROOT).as_posix(), "sha256": sha(Path(__file__))},
                "e6_metric_recomputed": False, "manual_review_status": validation["manual_review_status"]}
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    checksum_path = OUT / f"{PREFIX}checksums.sha256"
    checksum_paths = output_paths + [metadata_path, Path(__file__)]
    checksum_path.write_text("".join(f"{sha(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in checksum_paths))
    for line in checksum_path.read_text().splitlines():
        digest, relative = line.split("  ", 1)
        check(ROOT / relative, digest)
    print("STEP E7: PASS", flush=True)


if __name__ == "__main__":
    main()
