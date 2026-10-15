#!/usr/bin/env python3
"""Render the 60 protocol-native F1 heatmaps from the frozen display ledger."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
STEP1 = ROOT / "docs/experiments/maideup_heatmap_step1_v1/heatmap_contract_v1.yaml"
STEP3C = ROOT / "data/evaluation/maideup_heatmap_step3c_v1"
LEDGER = STEP3C / "heatmap_step3c_display_metrics_v1.csv.gz"
OUT = ROOT / "data/evaluation/maideup_heatmap_step4_v1"
SCRIPT = Path(__file__).resolve()
METHODS = ("TRADITIONAL", "ZS_BINARY", "ZS_CONFIDENCE", "FS_BINARY", "FS_CONFIDENCE")
METHOD_NAMES = {"TRADITIONAL": "Traditional Detector", "ZS_BINARY": "ZS Binary",
                "ZS_CONFIDENCE": "ZS Confidence", "FS_BINARY": "FS Binary", "FS_CONFIDENCE": "FS Confidence"}
LANGUAGES = ("Chinese", "English", "French", "German", "Italian", "Korean", "Romanian", "Russian", "Spanish", "Turkish")
BACKENDS = ("qwen35_9b", "gemma3_12b", "llama31_8b_instruct", "ministral_8b",
            "aya_expanse_8b", "command_r7b", "phi_4", "pangea_7b")
BACKEND_LABELS = ("Qwen 3.5\n9B", "Gemma 3\n12B", "Llama 3.1\n8B", "Ministral\n8B",
                  "Aya Expanse\n8B", "Command\nR7B", "Phi-4", "Pangea\n7B")
FONT_PATH = Path("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf")
BOLD_PATH = Path("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf")
SCALE = 2
COLORS = ((68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37))
MANIFEST_FIELDS = ("figure_id", "method", "panel", "language", "metric", "input_display_ledger",
                   "input_display_ledger_sha256", "figure_filename_pdf", "figure_filename_png",
                   "figure_data_row_count", "vmin", "vmax", "annotation_precision", "backend_order",
                   "language_order", "plot_script_sha256", "diagonal_source", "off_diagonal_source",
                   "figure_pdf_sha256", "figure_png_sha256")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def color(value):
    """One fixed, sequential viridis-like palette over the full [0, 1] range."""
    v = max(0.0, min(1.0, value)) * (len(COLORS) - 1)
    low = min(int(v), len(COLORS) - 2)
    t = v - low
    return tuple(round(COLORS[low][i] * (1 - t) + COLORS[low + 1][i] * t) for i in range(3))


def contrast(rgb):
    luminance = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255
    return (22, 29, 37) if luminance > 0.52 else (255, 255, 255)


class Canvas:
    """Shared vector/raster drawing primitives in top-left logical coordinates."""

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.image = Image.new("RGB", (width * SCALE, height * SCALE), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.ops = []
        self.fonts = {}

    def font(self, size, bold=False):
        key = (size, bold)
        if key not in self.fonts:
            self.fonts[key] = ImageFont.truetype(str(BOLD_PATH if bold else FONT_PATH), size * SCALE)
        return self.fonts[key]

    @staticmethod
    def rgb(rgb):
        return " ".join(f"{component / 255:.6f}" for component in rgb)

    def rect(self, x, y, width, height, fill, stroke=None, stroke_width=0.5):
        box = (round(x * SCALE), round(y * SCALE), round((x + width) * SCALE), round((y + height) * SCALE))
        self.draw.rectangle(box, fill=fill, outline=stroke, width=max(1, round(stroke_width * SCALE)) if stroke else 1)
        self.ops.append(f"{self.rgb(fill)} rg {x:.3f} {self.height-y-height:.3f} {width:.3f} {height:.3f} re f")
        if stroke:
            self.ops.append(f"{self.rgb(stroke)} RG {stroke_width:.3f} w {x:.3f} {self.height-y-height:.3f} {width:.3f} {height:.3f} re S")

    def text(self, x, y, value, size=12, fill=(30, 41, 54), bold=False, align="left"):
        font = self.font(size, bold)
        for line_number, line in enumerate(value.split("\n")):
            yy = y + line_number * (size + 3)
            width = self.draw.textbbox((0, 0), line, font=font)[2] / SCALE
            xx = x - width / 2 if align == "center" else x - width if align == "right" else x
            self.draw.text((round(xx * SCALE), round(yy * SCALE)), line, font=font, fill=fill)
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            face = "F2" if bold else "F1"
            self.ops.append(f"BT /{face} {size:.3f} Tf {self.rgb(fill)} rg 1 0 0 1 {xx:.3f} {self.height-yy-size:.3f} Tm ({escaped}) Tj ET")

    def vertical_text(self, x, center_y, value, size=15, fill=(30, 41, 54)):
        font = self.font(size)
        width = self.draw.textbbox((0, 0), value, font=font)[2]
        height = size * SCALE + 8
        tile = Image.new("RGBA", (width + 8, height), (255, 255, 255, 0))
        ImageDraw.Draw(tile).text((2, 0), value, font=font, fill=fill)
        tile = tile.rotate(90, expand=True)
        self.image.paste(tile, (round(x*SCALE - tile.width/2), round(center_y*SCALE - tile.height/2)), tile)
        escaped = value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        text_width = width / SCALE
        self.ops.append(f"BT /F1 {size:.3f} Tf {self.rgb(fill)} rg 0 1 -1 0 {x:.3f} "
                        f"{self.height-center_y-text_width/2:.3f} Tm ({escaped}) Tj ET")

    def save_pdf(self, path):
        content = ("\n".join(self.ops) + "\n").encode("ascii")
        page = f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.width} {self.height}] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>".encode()
        objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
                   b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>", page,
                   b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
                   b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
                   b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"endstream"]
        data = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for number, obj in enumerate(objects, 1):
            offsets.append(len(data))
            data.extend(f"{number} 0 obj\n".encode() + obj + b"\nendobj\n")
        start = len(data)
        data.extend(f"xref\n0 {len(objects)+1}\n0000000000 65535 f \n".encode())
        for offset in offsets[1:]:
            data.extend(f"{offset:010d} 00000 n \n".encode())
        data.extend(f"trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
        path.write_bytes(data)


def axis_labels(method, panel):
    if panel == "SEEN":
        if method == "TRADITIONAL": return "Target / test generator", "Language"
        return "Judge backend", "Language"
    if panel == "LOGO":
        if method == "TRADITIONAL": return "Held-out / test generator", "Language"
        return "Judge backend", "Language"
    if method == "TRADITIONAL": return "Target / test generator", "Source / training generator"
    if method.startswith("ZS_"): return "Judge backend", "Evaluated / generated backend"
    return "Judge backend", "Demonstration source generator"


def render(method, panel, language, matrix, pdf_path, png_path):
    is_matrix = panel == "CROSS_MATRIX"
    row_labels = BACKEND_LABELS if is_matrix else LANGUAGES
    row_count = len(row_labels)
    cell_width, cell_height = 78, (68 if is_matrix else 58)
    left, top = (224 if is_matrix else 158), 88
    plot_width, plot_height = cell_width * 8, cell_height * row_count
    canvas = Canvas(left + plot_width + 100, top + plot_height + 145)
    title_panel = "Cross Matrix" if is_matrix else "LOGO" if panel == "LOGO" else "Seen"
    title = f"{METHOD_NAMES[method]} | {title_panel}"
    if language: title += f" | {language}"
    title += " | F1_AI"
    canvas.text(canvas.width/2, 29, title, size=22, bold=True, align="center")
    for i, row in enumerate(matrix):
        for j, entry in enumerate(row):
            value = float(entry["f1_ai"])
            fill = color(value)
            x, y = left + j * cell_width, top + i * cell_height
            canvas.rect(x, y, cell_width, cell_height, fill, stroke=(245, 247, 250))
            canvas.text(x + cell_width/2, y + cell_height/2 - 10, f"{value:.2f}", size=15,
                        fill=contrast(fill), bold=True, align="center")
    for i, label in enumerate(row_labels):
        canvas.text(left - 13, top + i*cell_height + cell_height/2 - 8, label, size=13,
                    align="right")
    for j, label in enumerate(BACKEND_LABELS):
        canvas.text(left + j*cell_width + cell_width/2, top + plot_height + 11, label,
                    size=12, align="center")
    xlabel, ylabel = axis_labels(method, panel)
    canvas.text(left + plot_width/2, top + plot_height + 75, xlabel, size=16, align="center")
    canvas.vertical_text(31, top + plot_height/2, ylabel, size=15)
    bar_x = left + plot_width + 27
    segments = 100
    for segment in range(segments):
        y = top + plot_height * segment / segments
        value = 1 - (segment + 0.5) / segments
        canvas.rect(bar_x, y, 19, plot_height/segments + 0.5, color(value))
    for value in (1.0, 0.75, 0.5, 0.25, 0.0):
        canvas.text(bar_x + 27, top + plot_height*(1-value)-7, f"{value:.2f}", size=11)
    canvas.text(bar_x + 9, top - 26, "F1", size=13, bold=True, align="center")
    canvas.image.save(png_path, format="PNG", optimize=True)
    canvas.save_pdf(pdf_path)


def main():
    require(not OUT.exists(), "Step-4 output directory already exists")
    require(FONT_PATH.is_file() and BOLD_PATH.is_file(), "frozen font files unavailable")
    contract = STEP1.read_text()
    require("language_order: [" + ", ".join(LANGUAGES) + "]" in contract, "Step-1 language order")
    require("unified_figure_backend_order: [" + ", ".join(BACKENDS) + "]" in contract, "Step-1 backend order")
    step3c = json.loads((STEP3C / "heatmap_step3c_manifest_v1.json").read_text())
    require(step3c["status"] == "PASS" and step3c["analysis_namespace"] == "PROTOCOL_NATIVE", "Step-3C gate")
    ledger_meta = step3c["outputs"]["display_metrics"]
    require(ledger_meta["path"] == str(LEDGER.relative_to(ROOT)), "Step-3C display path")
    ledger_hash = sha(LEDGER)
    require(ledger_hash == ledger_meta["sha256"] and LEDGER.stat().st_size == ledger_meta["bytes"],
            "Step-3C display ledger hash/size")
    all_rows = []
    with gzip.open(LEDGER, "rt", encoding="utf-8", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            require(row["analysis_namespace"] == "PROTOCOL_NATIVE" and
                    row["source_metric_row_id"].startswith("metric_") and
                    "matched" not in row["source_metric_row_id"].lower(), f"native namespace: display row {index}")
            require(row["method"] in METHODS and row["figure_panel"] in {"SEEN", "LOGO", "CROSS_MATRIX"},
                    f"method/panel: display row {index}")
            require(row["language"] in LANGUAGES and int(row["language_index"]) == LANGUAGES.index(row["language"]),
                    f"language order: display row {index}")
            require(row["cell_col_backend"] in BACKENDS and int(row["col_backend_index"]) == BACKENDS.index(row["cell_col_backend"]),
                    f"column order: display row {index}")
            if row["figure_panel"] == "CROSS_MATRIX":
                require(row["cell_row_backend"] in BACKENDS and
                        int(row["row_backend_index"]) == BACKENDS.index(row["cell_row_backend"]),
                        f"row order: display row {index}")
            else:
                require(row["cell_row_backend"] == row["row_backend_index"] == "", f"panel row role: display row {index}")
            value = float(row["f1_ai"])
            require(0 <= value <= 1, f"F1 range: display row {index}")
            row["_row_number"] = index
            all_rows.append(row)
    require(len(all_rows) == 4000, "Step-3C display row count")
    by_figure = defaultdict(list)
    seen = {}
    for row in all_rows:
        key = (row["method"], row["figure_panel"], row["language"] if row["figure_panel"] == "CROSS_MATRIX" else "")
        by_figure[key].append(row)
        if row["figure_panel"] == "SEEN":
            seen_key = (row["method"], row["language"], row["cell_col_backend"])
            require(seen_key not in seen, f"duplicate Seen display cell: {seen_key}")
            seen[seen_key] = row
    require(len(by_figure) == 60 and len(seen) == 400, "figure/Seen universe")
    OUT.mkdir()
    figures = OUT / "figures"
    figures.mkdir()
    records, consumed = [], Counter()
    panel_counts = Counter(); diagonal = Counter()
    for method in METHODS:
        for panel, languages in (("SEEN", ("",)), ("LOGO", ("",)), ("CROSS_MATRIX", LANGUAGES)):
            for language in languages:
                key = (method, panel, language)
                rows = by_figure[key]
                expected = 64 if panel == "CROSS_MATRIX" else 80
                require(len(rows) == expected, f"figure row count: {key}")
                matrix = [[None for _ in BACKENDS] for _ in (BACKENDS if panel == "CROSS_MATRIX" else LANGUAGES)]
                for row in rows:
                    i = int(row["row_backend_index"]) if panel == "CROSS_MATRIX" else int(row["language_index"])
                    j = int(row["col_backend_index"])
                    require(matrix[i][j] is None, f"duplicate matrix coordinate: {key}/{i}/{j}")
                    require(panel != "CROSS_MATRIX" or row["language"] == language, f"Cross language: {key}/{i}/{j}")
                    if panel == "CROSS_MATRIX":
                        expected_regime = "SEEN" if i == j else "CROSS"
                        require(row["cell_regime"] == expected_regime, f"Cross regime: {key}/{i}/{j}")
                        diagonal[expected_regime] += 1
                        if i == j:
                            source = seen[(method, language, row["cell_col_backend"])]
                            require(row["source_metric_row_id"] == source["source_metric_row_id"] and
                                    row["f1_ai"] == source["f1_ai"], f"Cross diagonal Seen source: {key}/{i}/{j}")
                    else:
                        require(row["cell_regime"] == panel, f"Seen/LOGO regime: {key}/{i}/{j}")
                    matrix[i][j] = row
                    consumed[row["_row_number"]] += 1
                require(all(cell is not None for line in matrix for cell in line), f"incomplete matrix: {key}")
                panel_counts[panel] += expected
                stem = f"{method.lower()}_{'cross_' + language.lower() if panel == 'CROSS_MATRIX' else panel.lower()}_f1"
                pdf_path, png_path = figures / (stem + ".pdf"), figures / (stem + ".png")
                render(method, panel, language, matrix, pdf_path, png_path)
                records.append({"figure_id": stem, "method": method, "panel": panel, "language": language,
                                "metric": "F1_AI", "input_display_ledger": str(LEDGER.relative_to(ROOT)),
                                "input_display_ledger_sha256": ledger_hash,
                                "figure_filename_pdf": str(pdf_path.relative_to(OUT)),
                                "figure_filename_png": str(png_path.relative_to(OUT)),
                                "figure_data_row_count": expected, "vmin": "0.0", "vmax": "1.0",
                                "annotation_precision": 2, "backend_order": json.dumps(BACKENDS),
                                "language_order": json.dumps(LANGUAGES), "plot_script_sha256": sha(SCRIPT),
                                "diagonal_source": "SEEN" if panel == "CROSS_MATRIX" else "",
                                "off_diagonal_source": "CROSS" if panel == "CROSS_MATRIX" else "",
                                "figure_pdf_sha256": sha(pdf_path), "figure_png_sha256": sha(png_path)})
    require(len(records) == 60 and panel_counts == Counter({"SEEN":400, "LOGO":400, "CROSS_MATRIX":3200}),
            "figure/display accounting")
    require(len(consumed) == 4000 and set(consumed.values()) == {1}, "exact display-row coverage")
    require(diagonal == Counter({"SEEN":400, "CROSS":2800}), "Cross diagonal/off-diagonal accounting")
    manifest_path = OUT / "heatmap_step4_figure_manifest_v1.csv"
    with manifest_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader(); writer.writerows(records)
    validation = {"schema_version": "maideup_heatmap_step4_validation_v1", "status": "PASS",
                  "analysis_namespace": "PROTOCOL_NATIVE", "figure_count": len(records),
                  "pdf_count": len(list(figures.glob("*.pdf"))), "png_count": len(list(figures.glob("*.png"))),
                  "display_rows_consumed_once": len(consumed), "panel_value_counts": dict(panel_counts),
                  "cross_regime_counts": dict(diagonal), "input_display_ledger_sha256": ledger_hash,
                  "plot_script_sha256": sha(SCRIPT), "common_scale": [0.0, 1.0],
                  "annotation_precision": 2, "step3d_inputs_used": False, "metric_recomputed": False,
                  "visual_qa_status": "PENDING_MANUAL_INSPECTION"}
    validation_path = OUT / "heatmap_step4_validation_v1.json"
    validation_path.write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")
    audit_path = OUT / "heatmap_step4_audit_v1.md"
    audit_path.write_text("# Step 4 primary heatmap audit\n\n"
                          "The 60 figures use only the frozen Step-3C PROTOCOL_NATIVE display ledger. "
                          "The plotting path reads stored F1_AI values and rounds only annotations. "
                          "All 4,000 display rows were consumed exactly once. Each Cross diagonal uses "
                          "the matching Seen display row; off-diagonal rows retain CROSS provenance. "
                          "All figures use one fixed 0-1 sequential color scale.\n\n"
                          "Visual QA: pending representative PNG inspection.\n")
    print(json.dumps({"status": "RENDERED_PENDING_VISUAL_QA", "figures": len(records),
                      "display_rows": len(consumed)}))


if __name__ == "__main__":
    main()
