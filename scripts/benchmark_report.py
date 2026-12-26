"""Render the released Chinese experiment narrative as a native, editable Word document."""

from pathlib import Path
import re
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor, Twips

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "bench_v1" / "README.md"
OUTPUT = ROOT / "experiments" / "bench_v1" / "模型权重编辑 Benchmark 综合实验报告.docx"
BLACK = RGBColor(0, 0, 0)
# Relative column widths in the native tables in this edition.
WIDTHS = [
    (14, 17, 15, 23, 31),
    (29, 13, 58),
    (20, 17, 21, 42),
    (24, 19, 19, 19, 19),
    (25, 20, 24, 31),
    (28, 20, 23, 29),
    (24, 15, 16, 25, 20),
    (24, 13, 29, 34),
    (29, 19, 21, 31),
    (11, 44, 19, 26),
    (31, 12, 18, 19, 20),
    (32, 24, 18, 26),
    (32, 27, 41),
]


def props(obj, size, bold):
    obj.font.name = "Arial"
    obj.font.size = Pt(size)
    obj.font.bold = bold
    obj.font.color.rgb = BLACK
    r = obj._element.get_or_add_rPr()
    f = r.find(qn("w:rFonts"))
    f.set(qn("w:eastAsia"), "等线")
    f.set(qn("w:cs"), "Arial")
    for attr in ("asciiTheme", "eastAsiaTheme", "hAnsiTheme", "cstheme"):
        f.attrib.pop(qn("w:" + attr), None)


def style_document(d):
    sec = d.sections[0]
    sec.page_width = Twips(11905)
    sec.page_height = Twips(16840)
    sec.left_margin = sec.right_margin = Cm(3.175)
    sec.top_margin = sec.bottom_margin = Cm(2.54)
    for name, size, before, after in [
        ("Normal", 11, 6, 6),
        ("Title", 26, 24, 24),
        ("Heading 1", 16, 16, 6),
        ("Heading 2", 15, 15, 6),
    ]:
        style = d.styles[name]
        props(style, size, name != "Normal")
        f = style.paragraph_format
        f.space_before = Pt(before)
        f.space_after = Pt(after)
        f.line_spacing = 1.2
        f.left_indent = Pt(0)
        f.alignment = WD_ALIGN_PARAGRAPH.LEFT
        f.keep_with_next = name != "Normal"
        f.keep_together = name != "Normal"
        f.widow_control = True
        for node in style.element.xpath("./w:pPr/w:pBdr|./w:rPr/w:spacing|./w:rPr/w:kern"):
            node.getparent().remove(node)


def prose(d, text):
    lines = [("### ", "Heading 2", 15), ("## ", "Heading 1", 16), ("# ", "Title", 26)]
    for prefix, role, size in lines:
        if text.startswith(prefix):
            p = d.add_paragraph(style=role)
            props(p.add_run(text[len(prefix) :]), size, True)
            return
    p = d.add_paragraph(style="Normal")
    for i, v in enumerate(text.split("**")):
        if v:
            props(p.add_run(v), 11, i % 2 == 1)
    if text.startswith("**"):
        p.paragraph_format.keep_with_next = True


def grid(d, block, j):
    data = [[c.strip() for c in line.strip("|").split("|")] for line in block.splitlines()]
    widths = WIDTHS[j]
    if not all(len(row) == len(widths) for row in data):
        raise ValueError("unexpected columns in table " + str(j))
    rows = [data[0]] + data[2:]
    t = d.add_table(rows=len(rows), cols=len(widths))
    t.autofit = False
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    available = d.sections[0].page_width - d.sections[0].left_margin - d.sections[0].right_margin
    for col, ratio in zip(t.columns, widths):
        col.width = int(available * ratio / sum(widths))
    tpr = t._tbl.tblPr
    bd = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement("w:" + side)
        for k, v in {"val": "single", "color": "B6B6B6", "sz": "4"}.items():
            e.set(qn("w:" + k), v)
        bd.append(e)
    tpr.append(bd)
    pad = OxmlElement("w:tblCellMar")
    for name, w in (("top", "55"), ("bottom", "55"), ("left", "60"), ("right", "60")):
        cell = OxmlElement("w:" + name)
        cell.set(qn("w:type"), "dxa")
        cell.set(qn("w:w"), w)
        pad.append(cell)
    tpr.append(pad)
    for i, (row, values) in enumerate(zip(t.rows, rows)):
        tr = row._tr.get_or_add_trPr()
        tr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            tr.append(OxmlElement("w:tblHeader"))
        for k, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = t.columns[k].width
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            f = p.paragraph_format
            f.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT
                if k == 0 or (j, k) in ((0, 4), (1, 2), (2, 3), (9, 1), (12, 1), (12, 2))
                else WD_ALIGN_PARAGRAPH.CENTER
            )
            f.line_spacing = 1.15
            f.space_before = f.space_after = Pt(1)
            f.keep_together = True
            f.keep_with_next = i < len(rows) - 1
            props(p.add_run(value), 10, i == 0)


def build(source=SOURCE, output=OUTPUT):
    d = Document()
    style_document(d)
    text = source.read_text(encoding="utf-8-sig")
    n = 0
    for block in re.split(r"\n\s*\n", text.strip()):
        if block.startswith("|"):
            grid(d, block, n)
            n += 1
        else:
            prose(d, block)
    if n != len(WIDTHS):
        raise ValueError("report table inventory changed")
    cp = d.core_properties
    cp.author = "Weight Editing Benchmark"
    cp.title = d.paragraphs[0].text
    cp.subject = "综合题库、模型评测和对照实验"
    cp.comments = ""
    output.parent.mkdir(parents=True, exist_ok=True)
    d.save(output)
    print(output, len(d.paragraphs), "paragraphs", len(d.tables), "tables")


if __name__ == "__main__":
    build()
