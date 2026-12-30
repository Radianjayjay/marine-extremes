"""Build bilingual SVG charts for the README and portal with the standard library."""

import csv
import json
from collections import defaultdict
from html import escape
from math import log
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "docs" / "figures"
INK, SUB, GRID = "#132d46", "#486078", "#d6e2ee"
BLUE, TEAL, SLATE = "#005dce", "#007c78", "#57738f"


def display_name(tool):
    if tool == "MX":
        return "marine-extremes"
    return tool.replace("MATLAB detectc", "m_mhw detectc")


def timings():
    groups = defaultdict(list)
    with (HERE / "precision.csv").open() as fp:
        for row in csv.DictReader(fp):
            groups[row["working_dtype"]].append(row)
    with (HERE / "runs.csv").open() as fp:
        for row in csv.DictReader(fp):
            if row["tool"] != "MX":
                groups[display_name(row["tool"])].append(row)
    results = []
    for name, rows in groups.items():
        if len(rows) != 3 or len({r["events"] for r in rows}) != 1:
            raise ValueError(f"Expected three runs with identical counts for {name}")
        lo, mid, hi = sorted(float(r["wall_seconds"]) for r in rows)
        pss = median(float(r["peak_pss_gib"]) for r in rows)
        results.append((name, lo, mid, hi, pss, int(rows[0]["events"])))
    return sorted(results, key=lambda row: row[2])


class Chart:
    def __init__(self, small, height, heading, scope, zh):
        self.small = small
        self.w = 384 if small else 880
        self.right = self.w - (16 if small else 24)
        self.left = self.w - self.right
        lang = "zh-CN" if zh else "en"
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" lang="{lang}" width="{self.w}" height="{height}" '
            f'viewBox="0 0 {self.w} {height}" role="img" aria-labelledby="heading">',
            f'<title id="heading">{heading} · {scope}</title>',
            '<style>text{font-family:Arial,"Helvetica Neue","PingFang SC","Microsoft YaHei",'
            '"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}</style>',
            f'<rect x=".5" y=".5" width="{self.w - 1}" height="{height - 1}" rx="17" fill="#fff" stroke="{GRID}"/>',
        ]
        title_size = (21 if small else 25) if zh else (18 if small else 23)
        self.text(self.left, 35 if small else 41, heading, title_size, bold=True)
        self.text(
            self.left if small else self.right, 61 if small else 40, scope, 15 if small else 16, SUB, end=not small
        )

    def text(self, x, y, value, size=17, color=INK, *, bold=False, end=False):
        attrs = (' font-weight="700"' if bold else "") + (' text-anchor="end"' if end else "")
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}"{attrs}>{escape(value)}</text>')

    def line(self, x, y, x2, y2, color=GRID, width=1):
        self.parts.append(f'<path d="M{x:g} {y:g}L{x2:g} {y2:g}" stroke="{color}" stroke-width="{width}"/>')

    def band(self, x, y, width, height, color, radius=4):
        self.parts.append(
            f'<rect x="{x:g}" y="{y:g}" width="{width:g}" height="{height}" rx="{radius}" fill="{color}"/>'
        )

    def axis(self, x0, x1, start, base, low, high, ticks, *, logarithmic=False):
        def pos(t):
            if not low <= t <= high:
                raise ValueError(f"{t} is outside the axis")
            fraction = log(t / low) / log(high / low) if logarithmic else (t - low) / (high - low)
            return x0 + (x1 - x0) * fraction

        for tick in ticks:
            x = pos(tick)
            if not self.small:
                self.line(x, start, x, base, GRID)
            self.parts.append(
                f'<text x="{x:.2f}" y="{base + 19}" font-size="14" fill="{SUB}" text-anchor="middle">{tick:,}</text>'
            )
        return pos

    def dot(self, x, y, color):
        self.parts.append(f'<circle cx="{x:.2f}" cy="{y}" r="5" stroke="#fff" stroke-width="1" fill="{color}"/>')

    def save(self, name, zh):
        lang = "zh" if zh else "en"
        suffix = "-mobile" if self.small else ""
        (OUT / f"{name}-{lang}{suffix}.svg").write_text("\n".join([*self.parts, "</svg>", ""]), encoding="utf-8")


def performance(zh, small):
    rows = timings()
    variants = {
        "float32": "单精度（默认）" if zh else "Single (default)",
        "float64": "双精度" if zh else "Double",
    }
    start, step = (108, 68) if small else (100, 52)
    base = start + step * len(rows)
    chart = Chart(
        small,
        base + (120 if small else 88),
        "海洋热浪检测性能测试" if zh else "Marine heatwave detection benchmark",
        "全球 1° OISST · 1982–2025 · 8 核" if zh else "1° OISST · 1982–2025 · 8 cores",
        zh,
    )
    left, right = chart.left, chart.right
    x0, x1 = (16, 166) if small else (220, 484)
    time_end, mem_end = (261, right) if small else (576, 742)
    chart.line(left, 76 if small else 60, right, 76 if small else 60)
    chart.text(left, 98 if small else 86, "检测工具" if zh else "Implementation", 15, SUB, bold=True)
    chart.text(right, 98 if small else 86, "热浪数" if zh else "Events", 15, SUB, bold=True, end=True)
    if not small:
        chart.text(x0, 86, "总耗时（秒，对数轴）" if zh else "Elapsed time (s, log scale)", 15, SUB, bold=True)
        chart.text(mem_end, 86, "峰值 PSS (GiB)" if zh else "Peak PSS (GiB)", 15, SUB, bold=True, end=True)
    for i, (name, *_rest) in enumerate(rows):
        if name in variants:
            chart.band(left - 9, start + step * i, right - left + 18, step, "#edf6ff", 7)

    pos = chart.axis(x0, x1, start, base, 10, 2000, (10, 30, 100, 300, 1000), logarithmic=True)
    for i, (label, lo, mid, hi, pss, events) in enumerate(rows):
        mx = label in variants
        color, mark = (BLUE, BLUE) if mx else (INK, SLATE)
        y = start + step * i + (22 if small else 32)
        if mx:
            chart.text(left, y if small else y - 10, "marine-extremes", 16, color, bold=True)
            chart.text(160 if small else left, y if small else y + 10, variants[label], 14, color,
                       bold=label == "float32")
        else:
            chart.text(left, y, label, 16, color)
        chart.text(right, y, f"{events:,}", 16, color, end=True)
        if small:
            if i and not mx:
                chart.line(left, y - 22, right, y - 22, "#e8eef4")
            y += 29
        cy = y - 6
        chart.line(x0, cy, x1, cy, "#dce6ef", 2)
        chart.line(x0, cy, pos(mid), cy, "#8abfff" if mx else "#adc2d6", 3)
        chart.line(pos(lo), cy, pos(hi), cy, mark, 3)
        for t in (lo, hi):
            chart.line(pos(t), cy - 3, pos(t), cy + 3, mark, 1.5)
        chart.dot(pos(mid), cy, mark)
        chart.text(
            time_end, y, f"{mid:,.2f}" + (" s" if small else ""), 16 if small else 17, color, bold=True, end=True
        )
        if not small:
            if not 0 <= pss <= 22:
                raise ValueError("Peak PSS exceeds the 0–22 GiB scale")
            chart.band(602, cy - 5, 82, 10, "#e5edf3")
            chart.band(602, cy - 5, pss / 22 * 82, 10, TEAL if mx else "#8ba7bc")
        chart.text(mem_end, y, f"{pss:.2f}" + (" GiB" if small else ""), 16, TEAL if mx else INK, bold=mx, end=True)
    if small:
        note = "对数轴为耗时（秒） · 内存为峰值 PSS" if zh else "Log time axis (s)  ·  Peak memory (PSS)"
        chart.text(left, base + 43, note, 14, SUB)
    note = (
        "耗时和内存均取 3 次运行的中位数。圆点表示耗时中位数，短线标出最短和最长耗时。"
        if zh
        else "Median of three runs. Dots mark median time and whiskers show the minimum and maximum."
    )
    if small:
        note = "每组 3 次，圆点为中位数，短线为最小值至最大值。" if zh else "Three runs  ·  Median and min–max range"
    chart.text(left, base + (63 if small else 47), note, 14 if small else 15, SUB)
    precision = '两种精度均用 compat="m_mhw"。' if zh else 'Both precision runs used compat="m_mhw".'
    archive = "其他工具的归档测试使用了不同的集群硬件。" if zh else "Archived cluster runs used different hardware."
    if small:
        chart.text(left, base + 83, precision, 14, SUB)
        chart.text(left, base + 103, archive, 14, SUB)
    else:
        chart.text(left, base + 69, f"{precision} {archive}", 15, SUB)
    chart.save("oisst", zh)


def agreement(zh, small):
    data = json.loads((HERE / "agreement.json").read_text())
    rows = data["agreement_vs_m_mhw"]
    total = next(iter(rows.values()))["reference_events"]
    top, step = (108, 68) if small else (100, 52)
    base = top + len(rows) * step
    chart = Chart(
        small,
        base + (77 if small else 63),
        "海洋热浪检测一致性检查" if zh else "Agreement in marine heatwave detection",
        f"{data['cells']} 个海洋格点   ·   {total:,} 次参考热浪"
        if zh
        else f"{data['cells']} ocean grid cells   ·   {total:,} reference events",
        zh,
    )
    left, right = chart.left, chart.right
    chart.line(left, 76 if small else 60, right, 76 if small else 60)
    chart.text(left, 98 if small else 86, "对照工具" if zh else "Implementation", 15, SUB, bold=True)
    chart.text(right, 98 if small else 86, "格点日 Jaccard" if zh else "Cell-day Jaccard", 15, SUB, bold=True, end=True)
    if not small:
        chart.text(220, 86, "未匹配的参考事件数" if zh else "Unmatched reference events", 15, SUB, bold=True)
        chart.text(697, 86, "事件匹配率" if zh else "Exact match", 15, SUB, bold=True, end=True)
    x0, x1 = (16, 166) if small else (220, 484)
    pos = chart.axis(x0, x1, top, base, 0, 15000, (0, 5000, 10000, 15000))
    for i, (name, r) in enumerate(rows.items()):
        if r["reference_events"] != total:
            raise ValueError("All comparisons must use the same reference")
        missing = total - r["exact_events"]
        y = top + i * step + (22 if small else 28)
        chart.text(left, y, display_name(name), 16)
        chart.text(right, y, f"{100 * r['jaccard']:.4f}%", 16, end=True)
        if small:
            if i:
                chart.line(left, y - 22, right, y - 22, "#e8eef4")
            y += 29
        cy = y - 6
        chart.line(x0, cy, x1, cy, "#dce6ef", 2)
        chart.line(x0, cy, pos(missing), cy, "#70bfb9", 4)
        chart.dot(pos(missing), cy, TEAL)
        chart.text(242 if small else 576, y, f"{missing:,}", 16, end=True)
        chart.text(right if small else 697, y, f"{r['exact_pct_of_reference']:.2f}%", 17, TEAL, bold=True, end=True)
    if small:
        chart.text(left, base + 43, "未匹配的参考事件数" if zh else "Unmatched reference events", 14, SUB)
        chart.text(right, base + 43, "事件匹配率" if zh else "Exact match", 14, SUB, end=True)
    note = (
        "以 marine-extremes 的检测结果为参照，格点、起始日和结束日均相同才算匹配。"
        if zh
        else "A match requires the same grid cell and start and end dates as the marine-extremes event."
    )
    if small:
        note = "以 marine-extremes 检出的热浪为参照。" if zh else "Reference events from marine-extremes."
    chart.text(left, base + (64 if small else 47), note, 14 if small else 15, SUB)
    chart.save("oisst-agreement", zh)


if __name__ == "__main__":
    for zh in (False, True):
        for small in (False, True):
            performance(zh, small)
            agreement(zh, small)
