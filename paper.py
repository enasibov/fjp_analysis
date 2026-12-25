"""Builds the manuscript (Word) from the experimental results."""
import json, os, re, collections
import numpy as np
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

R = "results"
FIG = "figs"

# ---------------------------------------------------------------- results ---
scal = {r["algo"]: r for r in json.load(open(f"{R}/summary_scaling_n.json"))}
scald = {r["algo"]: r for r in json.load(open(f"{R}/summary_scaling_d.json"))} if os.path.exists(f"{R}/summary_scaling_d.json") else {}
extra = json.load(open(f"{R}/extra.json"))
nontriv = {r["dataset"]: r for r in json.load(open(f"{R}/nontrivial.json"))}
Q = collections.OrderedDict()
for f in ["quality_part1.jsonl", "quality_part2.log"]:
    for line in open(f"{R}/{f}"):
        if line.startswith("{"):
            d = json.loads(line)
            Q[d["dataset"]] = d
sets = collections.defaultdict(list)
for line in open(f"{R}/sets.jsonl"):
    d = json.loads(line)
    if d.get("status") == "ok":
        sets[(d["dataset"], d["algo"])].append(d)


MEMFIX = {}
if os.path.exists(f"{R}/memfix.jsonl"):
    for line in open(f"{R}/memfix.jsonl"):
        d = json.loads(line)
        if d.get("status") == "ok" and d["file"] == "sets.jsonl":
            MEMFIX[(d["data"]["file"], d["algo"])] = d["mem_mb"]


def med(ds, a, key):
    v = sets.get((ds, a))
    if not v:
        return None
    if key == "mem_mb":
        f = v[0]["data"]["file"]
        if (f, a) in MEMFIX:
            return MEMFIX[(f, a)]
    return float(np.median([x[key] for x in v]))


def pt(algo, n):
    for (nn, t, m) in scal[algo]["pts"]:
        if nn == n:
            return t, m
    return None, None


def fmt_t(t):
    if t is None:
        return "–"
    if t < 0.001:
        return "<0.001"
    if t < 0.1:
        return f"{t:.3f}"
    if t < 10:
        return f"{t:.2f}"
    if t < 100:
        return f"{t:.1f}"
    return f"{t:.0f}"


def fmt_m(m):
    if m is None:
        return "–"
    if m < 1:
        return "<1"
    if m < 100:
        return f"{m:.1f}"
    return f"{m:,.0f}"


# ------------------------------------------------------------- docx utils ---
doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2.3))
sec.top_margin = sec.bottom_margin = Cm(2.3)

st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.font.size = Pt(11)
st.paragraph_format.space_after = Pt(4)
st.paragraph_format.line_spacing = 1.5
for lvl, size in [(1, 13), (2, 11.5), (3, 11)]:
    h = doc.styles[f"Heading {lvl}"]
    h.font.name = "Times New Roman"
    h.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    h.font.size = Pt(size)
    h.font.bold = True
    h.font.italic = lvl == 3
    h.font.color.rgb = RGBColor(0, 0, 0)
    h.paragraph_format.space_before = Pt(12 if lvl == 1 else 8)
    h.paragraph_format.space_after = Pt(4)
    h.paragraph_format.keep_with_next = True

import subprocess, tempfile, zipfile, hashlib
from lxml import etree
from docx.oxml import parse_xml
_OM = {}
MNS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def omml(latex):
    """LaTeX -> native Word equation (OMML) element, via pandoc."""
    if latex not in _OM:
        with tempfile.TemporaryDirectory() as td:
            md = os.path.join(td, "e.md"); out = os.path.join(td, "e.docx")
            open(md, "w", encoding="utf-8").write("$" + latex + "$\n")
            subprocess.run(["pandoc", md, "-o", out], check=True)
            xml = zipfile.ZipFile(out).read("word/document.xml")
        root = etree.fromstring(xml)
        el = root.find(".//{%s}oMath" % MNS)
        if el is None:
            raise ValueError("no math for " + latex)
        _OM[latex] = etree.tostring(el)
    return parse_xml(_OM[latex])


MATH = re.compile(r"(\$[^$]+\$)")
TOK = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|\^\{[^}]+\}|_\{[^}]+\})")


def add_runs(p, text, size=None, bold=False):
    # protect inline math, then apply emphasis markup, then emit text runs and equations in order
    maths = []

    def _keep(m):
        maths.append(m.group(0)[1:-1])
        return "\x00%d\x00" % (len(maths) - 1)

    text = MATH.sub(_keep, text)
    for part in TOK.split(text):
        if not part:
            continue
        sty = {}
        if part.startswith("**"):
            part, sty = part[2:-2], {"bold": True}
        elif part.startswith("*") and part.endswith("*") and len(part) > 1:
            part, sty = part[1:-1], {"italic": True}
        elif part.startswith("^{"):
            part, sty = part[2:-1], {"sup": True}
        elif part.startswith("_{"):
            part, sty = part[2:-1], {"sub": True}
        for j, seg in enumerate(re.split(r"\x00(\d+)\x00", part)):
            if j % 2 == 1:
                p._p.append(omml(maths[int(seg)]))
            elif seg:
                _emit(p, seg, size, bold, sty)
    return p


def _emit(p, text, size, bold, sty):
    if AUTO_MATH[0] and not sty.get("sup") and not sty.get("sub") and CPLX.search(text):
        pos = 0
        for m in CPLX.finditer(text):
            _run(p, text[pos:m.start()], size, bold, sty)
            p._p.append(omml(to_latex(m.group(0))))
            pos = m.end()
        _run(p, text[pos:], size, bold, sty)
    else:
        _run(p, text, size, bold, sty)


def _run(p, text, size, bold, sty):
    if not text:
        return
    r = p.add_run(text)
    if sty.get("bold") or bold:
        r.bold = True
    if sty.get("italic"):
        r.italic = True
    if sty.get("sup"):
        r.font.superscript = True
    if sty.get("sub"):
        r.font.subscript = True
    if size:
        r.font.size = Pt(size)


CPLX = re.compile(r"[OΘΩ]\((?:[^()]|\([^()]*\))*\)")
SUP = {"²": "^2", "³": "^3", "⁴": "^4", "⁵": "^5", "⁶": "^6"}
AUTO_MATH = [True]


def to_latex(s):
    s = s.replace("Θ", "\\Theta").replace("Ω", "\\Omega").replace("×", "\\times ").replace("log₂", "\\log_2 ")
    s = re.sub(r"\blog\b", r"\\log", s)
    for k, v in SUP.items():
        s = s.replace(k, v + " ")
    s = s.replace("α", "\\alpha ").replace("·", "\\cdot ").replace("−", "-")
    return s


def P(text, align="justify", size=None, indent=True, bold=False, space_after=None):
    p = doc.add_paragraph()
    if align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    elif align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if indent:
        p.paragraph_format.first_line_indent = Cm(0.6)
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    return add_runs(p, text, size, bold)


def EQ(latex, num):
    from docx.enum.text import WD_TAB_ALIGNMENT
    p = doc.add_paragraph()
    p.paragraph_format.tab_stops.add_tab_stop(Cm(8.2), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(16.4), WD_TAB_ALIGNMENT.RIGHT)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    p.add_run("\t")
    p._p.append(omml(latex))
    p.add_run(f"\t({num})")
    return p


def H(text, lvl=1):
    return doc.add_heading(text, level=lvl)


def BUL(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_runs(p, it)


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hexcolor)
    tcPr.append(sh)


def borders(table):
    tbl = table._tbl
    tblPr = tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge, val in [("top", "single"), ("bottom", "single"), ("insideH", "nil"), ("insideV", "nil"),
                      ("left", "nil"), ("right", "nil")]:
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), val)
        e.set(qn("w:sz"), "8")
        e.set(qn("w:color"), "000000")
        b.append(e)
    tblPr.append(b)


def TABLE(caption, header, rows, widths=None, size=8.5, notes=None):
    cp = doc.add_paragraph()
    cp.paragraph_format.keep_with_next = True
    cp.paragraph_format.space_before = Pt(8)
    add_runs(cp, caption, size=9.5)
    t = doc.add_table(rows=1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    borders(t)
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        add_runs(c.paragraphs[0], h, size=size, bold=True)
        c.paragraphs[0].paragraph_format.line_spacing = 1.0
        # bottom border for header
        tcPr = c._tc.get_or_add_tcPr()
        tb = OxmlElement("w:tcBorders")
        bt = OxmlElement("w:bottom")
        bt.set(qn("w:val"), "single"); bt.set(qn("w:sz"), "6"); bt.set(qn("w:color"), "000000")
        tb.append(bt); tcPr.append(tb)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            add_runs(cells[i].paragraphs[0], str(v), size=size)
            cells[i].paragraphs[0].paragraph_format.line_spacing = 1.0
            cells[i].paragraphs[0].paragraph_format.space_after = Pt(1)
            if i > 0:
                cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if widths:
        t.autofit = False
        for i, w in enumerate(widths):
            t.columns[i].width = Cm(w)
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    if notes:
        np_ = doc.add_paragraph()
        np_.paragraph_format.line_spacing = 1.0
        add_runs(np_, notes, size=8)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def FIGURE(path, caption, width=16):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Cm(width))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    c.paragraph_format.line_spacing = 1.0
    add_runs(c, caption, size=9.5)


# ================================================================ CONTENT ===
exec(open("paper_text.py", encoding="utf-8").read())

out = "/mnt/project-files/fjp-paper/FJP_complexity_comparative_analysis_draft.docx"
os.makedirs(os.path.dirname(out), exist_ok=True)
doc.save(out)
print("saved", out)
