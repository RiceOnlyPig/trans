#!/usr/bin/env python3
"""从 Ascend kernel_details.csv 生成《单层性能分析》格式 Excel，并计算单层性能得分。

用法:
    python make_score_excel.py <kernel_details.csv> [更多csv...] [-o 输出目录]

每个输入 csv 生成一个 <输出目录>/<csv文件名去掉.csv>-score.xlsx；
stdout 打印每个文件的得分（JSON Lines），多个输入时最后一行打印按耗时加权的汇总得分。

口径:
    只保留 Accelerator Core ∈ {AI_CORE, AI_VECTOR_CORE, MIX_AIC, MIX_AIV} 的计算算子；
    Duration ≥ 10us: score_i = max(9个ratio) / 0.8
    Duration < 10us: score_i = 1
    总得分 = Σ(Duration_i × score_i) / Σ(Duration_i)

Excel 格式（与《单层性能分析》表一致，数据从第 2 行开始，末行 SUM 汇总）:
    B=Name  C=Duration(us)  D~L=9个ratio  M=耗时占比(=C/$C$汇总行)
    N=max_ratio(=MAX(D:L))  O=理论ratio(0.8 或 "/")
    P=性能比值(=N/O，O为"/"时填数值1)  Q=算子单层性能(=P*M)
仅依赖 Python 标准库。
"""

import csv
import json
import math
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

COMPUTE_CORES = {"AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV"}
RATIO_COLS = [
    "aic_mac_ratio", "aic_scalar_ratio", "aic_mte1_ratio", "aic_mte2_ratio",
    "aic_fixpipe_ratio", "aiv_vec_ratio", "aiv_scalar_ratio", "aiv_mte2_ratio",
    "aiv_mte3_ratio",
]
HEADERS = ["Name", "Duration(us)"] + RATIO_COLS + [
    "耗时占比", "max_ratio", "理论ratio", "性能比值", "算子单层性能",
]
# 数据列 B..Q（A 列留空，与原表版式一致）
COL_LETTERS = ["B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L",
               "M", "N", "O", "P", "Q"]
DURATION_THRESHOLD_US = 10.0
THEORY_RATIO = 0.8

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
</Types>
"""

ROOT_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>
"""

WORKBOOK = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets>
<calcPr calcId="191029" fullCalcOnLoad="1"/>
</workbook>
"""

WORKBOOK_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>
"""

STYLES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>
<fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>
<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>
</styleSheet>
"""


def _num(text):
    try:
        v = float(str(text).strip())
        return v if math.isfinite(v) else 0.0
    except (TypeError, ValueError):
        return 0.0


def load_kernels(csv_path):
    """返回 [(name, duration, [9个ratio]), ...]，按 Duration 降序。"""
    rows = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            core = (row.get("Accelerator Core") or "").strip()
            if core not in COMPUTE_CORES:
                continue
            name = (row.get("Name") or "").strip()
            dur = _num(row.get("Duration(us)"))
            ratios = [_num(row.get(c)) for c in RATIO_COLS]
            rows.append((name, dur, ratios))
    rows.sort(key=lambda r: r[1], reverse=True)
    return rows


def kernel_score(duration, ratios):
    if duration >= DURATION_THRESHOLD_US:
        return max(ratios) / THEORY_RATIO
    return 1.0


def compute_score(rows):
    total = sum(r[1] for r in rows)
    if total <= 0:
        return 0.0, 0.0
    weighted = sum(r[1] * kernel_score(r[1], r[2]) for r in rows)
    return total, weighted / total


def _cell_str(ref, text):
    return f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(text))}</t></is></c>'


def _cell_num(ref, value):
    return f'<c r="{ref}"><v>{value!r}</v></c>'


def _cell_formula(ref, formula):
    return f'<c r="{ref}"><f>{escape(formula)}</f></c>'


def build_sheet_xml(rows):
    n = len(rows)
    sum_row = n + 2  # 第 1 行表头，第 2..n+1 行数据，第 n+2 行汇总
    parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">',
        f'<dimension ref="B1:Q{sum_row}"/>',
        '<sheetViews><sheetView workbookViewId="0"/></sheetViews>',
        '<cols>',
        '<col min="2" max="2" width="60" customWidth="1"/>',
        '<col min="3" max="12" width="14" customWidth="1"/>',
        '<col min="13" max="17" width="12" customWidth="1"/>',
        '</cols>',
        '<sheetData>',
    ]
    # 表头
    cells = [_cell_str(f"{COL_LETTERS[i]}1", HEADERS[i]) for i in range(len(HEADERS))]
    parts.append(f'<row r="1">{"".join(cells)}</row>')
    # 数据行
    for idx, (name, dur, ratios) in enumerate(rows):
        r = idx + 2
        cells = [_cell_str(f"B{r}", name), _cell_num(f"C{r}", dur)]
        for j, v in enumerate(ratios):
            cells.append(_cell_num(f"{COL_LETTERS[2 + j]}{r}", v))
        cells.append(_cell_formula(f"M{r}", f"C{r}/$C${sum_row}"))
        cells.append(_cell_formula(f"N{r}", f"MAX(D{r}:L{r})"))
        if dur >= DURATION_THRESHOLD_US:
            cells.append(_cell_num(f"O{r}", THEORY_RATIO))
            cells.append(_cell_formula(f"P{r}", f"N{r}/O{r}"))
        else:
            cells.append(_cell_str(f"O{r}", "/"))
            cells.append(_cell_num(f"P{r}", 1))
        cells.append(_cell_formula(f"Q{r}", f"P{r}*M{r}"))
        parts.append(f'<row r="{r}">{"".join(cells)}</row>')
    # 汇总行
    cells = [
        _cell_formula(f"C{sum_row}", f"SUM(C2:C{n + 1})"),
        _cell_formula(f"Q{sum_row}", f"SUM(Q2:Q{n + 1})"),
    ]
    parts.append(f'<row r="{sum_row}">{"".join(cells)}</row>')
    parts.append('</sheetData></worksheet>')
    return "".join(parts)


def write_xlsx(rows, out_path):
    sheet_xml = build_sheet_xml(rows)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", ROOT_RELS)
        z.writestr("xl/workbook.xml", WORKBOOK)
        z.writestr("xl/_rels/workbook.xml.rels", WORKBOOK_RELS)
        z.writestr("xl/styles.xml", STYLES)
        z.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def out_name_for(path):
    """kernel_details.csv 每 rank 同名，用上级 rank 目录名区分输出文件。"""
    if path.stem == "kernel_details" and path.parent.name == "ASCEND_PROFILER_OUTPUT":
        return path.parent.parent.name
    return path.stem


def main(argv):
    csv_paths = []
    outdir = Path(".")
    it = iter(range(1, len(argv)))
    i = 1
    while i < len(argv):
        if argv[i] in ("-o", "--outdir") and i + 1 < len(argv):
            outdir = Path(argv[i + 1])
            i += 2
        else:
            csv_paths.append(Path(argv[i]))
            i += 1
    if not csv_paths:
        print(__doc__)
        return 2
    outdir.mkdir(parents=True, exist_ok=True)

    agg_dur = 0.0
    agg_weighted = 0.0
    for path in csv_paths:
        rows = load_kernels(path)
        if not rows:
            print(f"警告: {path} 中没有计算算子行", file=sys.stderr)
            continue
        total, score = compute_score(rows)
        out_path = outdir / f"{out_name_for(path)}-score.xlsx"
        write_xlsx(rows, out_path)
        agg_dur += total
        agg_weighted += total * score
        print(json.dumps({
            "input": str(path),
            "excel": str(out_path),
            "kernels": len(rows),
            "total_duration_us": round(total, 2),
            "score": round(score, 6),
        }, ensure_ascii=False))
    if agg_dur > 0 and len(csv_paths) > 1:
        print(json.dumps({
            "aggregate_score": round(agg_weighted / agg_dur, 6),
            "total_duration_us": round(agg_dur, 2),
            "files": len(csv_paths),
        }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
