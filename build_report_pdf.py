"""
Build MovieIQ_Documentation.pdf from answers.md + the brief's structure.

Layout: each stage gets a coloured header bar; each numbered question is shown
in bold; OUR answer sits in a soft shaded box beneath it. The six charts in
assets/ are auto-embedded wherever the answer text references their filename.
Renders a small subset of Markdown (bold/italic/code, bullets, fenced code,
pipe tables) into ReportLab flowables. DejaVu fonts are registered so symbols
like chi-squared, mu, >=, sqrt and subscripts render correctly.
"""
import os
import re
import matplotlib
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image, KeepTogether, Preformatted,
                                HRFlowable)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader

HERE = "/sessions/gifted-youthful-lovelace/mnt/Innovexis internship projects/MovieIQ"
ANSWERS = os.path.join(HERE, "answers.md")
ASSETS = os.path.join(HERE, "assets")
OUT = "/sessions/gifted-youthful-lovelace/mnt/outputs/MovieIQ_Documentation.pdf"

# ---- palette (matches the app theme) -------------------------------------- #
NAVY   = colors.HexColor("#1F5C8B")
DARK   = colors.HexColor("#161A1D")
BOXBG  = colors.HexColor("#EEF3F8")   # soft blue = the "highlighted answer" fill
BOXEDGE= colors.HexColor("#1F5C8B")
SOFT   = colors.HexColor("#5B6B76")
TBLHEAD= colors.HexColor("#DCE6F0")
TBLALT = colors.HexColor("#F5F8FB")
LINE   = colors.HexColor("#C9D6E2")

# ---- fonts (full-unicode DejaVu) ------------------------------------------ #
FT = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
pdfmetrics.registerFont(TTFont("DJ", os.path.join(FT, "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DJ-B", os.path.join(FT, "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DJ-I", os.path.join(FT, "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DJ-BI", os.path.join(FT, "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFont(TTFont("DJ-M", os.path.join(FT, "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily("DJ", normal="DJ", bold="DJ-B", italic="DJ-I",
                              boldItalic="DJ-BI")

styles = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=styles["Normal"], fontName="DJ", fontSize=9.5,
                      leading=14, textColor=DARK, alignment=TA_LEFT, spaceAfter=5)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=14, bulletIndent=4,
                        spaceAfter=3)
QSTYLE = ParagraphStyle("q", parent=BODY, fontName="DJ-B", fontSize=10.5,
                        textColor=NAVY, leading=14, spaceBefore=4, spaceAfter=4)
INTRO = ParagraphStyle("intro", parent=BODY, fontName="DJ-I", fontSize=9,
                       textColor=SOFT, spaceAfter=6)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=8, textColor=SOFT,
                     alignment=TA_CENTER, spaceBefore=2, spaceAfter=8)
CODE = ParagraphStyle("code", parent=styles["Code"], fontName="DJ-M", fontSize=8.3,
                      leading=11, textColor=DARK, backColor=colors.HexColor("#F0F0F0"),
                      borderPadding=6, leftIndent=2, spaceBefore=2, spaceAfter=2)
TCELL = ParagraphStyle("tcell", parent=BODY, fontSize=8.3, leading=11, spaceAfter=0)
TCELL_H = ParagraphStyle("tcellh", parent=TCELL, fontName="DJ-B", textColor=NAVY)
TITLE = ParagraphStyle("title", parent=BODY, fontName="DJ-B", fontSize=20,
                       textColor=NAVY, leading=24, spaceAfter=2)
SUBT = ParagraphStyle("subt", parent=BODY, fontName="DJ-B", fontSize=12,
                      textColor=DARK, leading=15, spaceAfter=10)


# --------------------------------------------------------------------------- #
# inline markdown -> reportlab mini-markup
# --------------------------------------------------------------------------- #
def emph(text):
    """Convert **bold** / *italic* (incl. nested and *** ) to <b>/<i>, well-formed."""
    out, stack, i, n = [], [], 0, len(text)
    while i < n:
        c = text[i]
        if c == "*":
            j = i
            while j < n and text[j] == "*":
                j += 1
            rem = j - i
            while rem > 0:
                if rem >= 2 and stack and stack[-1] == "b":
                    stack.pop(); out.append("</b>"); rem -= 2
                elif rem >= 1 and stack and stack[-1] == "i":
                    stack.pop(); out.append("</i>"); rem -= 1
                elif rem >= 2:
                    stack.append("b"); out.append("<b>"); rem -= 2
                else:
                    stack.append("i"); out.append("<i>"); rem -= 1
            i = j
        else:
            out.append(c); i += 1
    while stack:
        out.append("</%s>" % stack.pop())
    return "".join(out)


def inline(text):
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # stash code spans so their contents (which may contain *) skip emphasis parsing
    codes = []

    def _stash(m):
        codes.append(m.group(1))
        return "\x00%d\x00" % (len(codes) - 1)

    text = re.sub(r"`([^`]+)`", _stash, text)
    text = emph(text)
    text = re.sub(r"\x00(\d+)\x00",
                  lambda m: '<font face="DJ-M" size="8.7">%s</font>' % codes[int(m.group(1))],
                  text)
    return text


IMG_W = {"genre_trends.png": 15.5, "feature_vs_success.png": 15.5}  # wide ones


def image_flowables(fname):
    """Return [image, caption] flowables (as separate rows -> box stays splittable)."""
    path = os.path.join(ASSETS, fname)
    if not os.path.exists(path):
        return []
    iw, ih = ImageReader(path).getSize()
    w_cm = IMG_W.get(fname, 11.5)
    w = w_cm * cm
    h = w * ih / iw
    cap = {
        "budget_vs_revenue.png": "Fig. Budget vs Revenue — strong positive link (r = +0.76).",
        "genre_trends.png": "Fig. Genre counts and success rates — success is flat across genres.",
        "feature_vs_success.png": "Fig. Popularity / runtime / vote_average barely differ between hits and flops.",
        "correlation_heatmap.png": "Fig. Correlation heatmap — only budget↔revenue is strong.",
        "confusion_matrix.png": "Fig. Confusion matrix — every film is predicted 'Success'.",
        "feature_importance.png": "Fig. Feature importance — numeric features dominate; genres ~0.",
    }.get(fname, "")
    img = Image(path, width=w, height=h)
    img.hAlign = "CENTER"
    return [img, Paragraph(cap, CAP)]


# --------------------------------------------------------------------------- #
# block parsing: turn a markdown body string into a list of flowables
# --------------------------------------------------------------------------- #
def parse_table(block_lines):
    rows = []
    for ln in block_lines:
        if re.match(r"^\s*\|?\s*:?-{2,}", ln):      # separator row
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        rows.append(cells)
    if not rows:
        return None
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    data = [[Paragraph(inline(c), TCELL_H if i == 0 else TCELL) for c in r]
            for i, r in enumerate(rows)]
    # For wide tables give the label column extra room so field names
    # (e.g. "vote_average") never break mid-word; share the rest evenly.
    avail = 15.4 * cm
    if ncol >= 6:
        first = 2.6 * cm
        colw = [first] + [(avail - first) / (ncol - 1)] * (ncol - 1)
    else:
        colw = None
    t = Table(data, colWidths=colw, repeatRows=1, hAlign="LEFT")
    pad = 4 if ncol >= 6 else 5
    ts = [("BACKGROUND", (0, 0), (-1, 0), TBLHEAD),
          ("GRID", (0, 0), (-1, -1), 0.4, LINE),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("LEFTPADDING", (0, 0), (-1, -1), pad),
          ("RIGHTPADDING", (0, 0), (-1, -1), pad),
          ("TOPPADDING", (0, 0), (-1, -1), 3),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    for r in range(1, len(rows)):
        if r % 2 == 0:
            ts.append(("BACKGROUND", (0, r), (-1, r), TBLALT))
    t.setStyle(TableStyle(ts))
    return t


def render_body(body):
    """Markdown body string -> list of flowables (paras, bullets, code, tables, images)."""
    flow = []
    lines = body.split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i]
        # fenced code block
        if ln.strip().startswith("```"):
            j = i + 1
            buf = []
            while j < len(lines) and not lines[j].strip().startswith("```"):
                buf.append(lines[j]); j += 1
            flow.append(Preformatted("\n".join(buf), CODE))   # verbatim (no markup)
            i = j + 1
            continue
        # table (a line with | and the next line a separator)
        if "|" in ln and i + 1 < len(lines) and re.match(r"^\s*\|?\s*:?-{2,}", lines[i + 1]):
            buf = []
            while i < len(lines) and "|" in lines[i]:
                buf.append(lines[i]); i += 1
            t = parse_table(buf)
            if t:
                flow.append(Spacer(1, 2)); flow.append(t); flow.append(Spacer(1, 4))
            continue
        # blank line
        if not ln.strip():
            i += 1
            continue
        # bullet
        if ln.strip().startswith("- "):
            flow.append(Paragraph(inline(ln.strip()[2:]), BULLET, bulletText="•"))
            i += 1
            continue
        # normal paragraph (gather until blank/table/code/bullet)
        buf = [ln]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].strip().startswith(("- ", "```", "|")):
            buf.append(lines[i]); i += 1
        para = " ".join(x.strip() for x in buf)
        refs = re.findall(r"assets/([A-Za-z_]+\.png)", para)
        residual = re.sub(r"assets/[A-Za-z_]+\.png", "", para)
        residual = re.sub(r"[`*_—\-\s]", "", residual)
        if residual:                       # real prose besides the chart reference
            flow.append(Paragraph(inline(para), BODY))
        for m in refs:                     # embed any charts referenced here
            flow.extend(image_flowables(m))
    return flow


def answer_box(flowables):
    """Wrap answer flowables in a soft shaded box with a navy left border.
    One flowable per row so the box can split across pages (fill + border repeat)."""
    if not flowables:
        flowables = [Paragraph("", BODY)]
    data = [[f] for f in flowables]
    inner = Table(data, colWidths=[16.4 * cm])
    inner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BOXBG),
        ("LINEBEFORE", (0, 0), (0, -1), 3, BOXEDGE),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (0, 0), 7),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return inner


def stage_header(text):
    bar = Table([[Paragraph(text, ParagraphStyle("sh", fontName="DJ-B", fontSize=13,
                                                  textColor=colors.white, leading=16))]],
                colWidths=[17 * cm])
    bar.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return bar


# --------------------------------------------------------------------------- #
# parse answers.md into (preamble, [(stage_title, intro, [(q, body)])])
# --------------------------------------------------------------------------- #
with open(ANSWERS, encoding="utf-8") as fh:
    raw = fh.read()

stage_chunks = raw.split("\n## ")[1:]         # [0] = preamble (title rebuilt below)

QHEAD = re.compile(r"^\*\*(\d+)\.\s+(.*?)\*\*(.*)$")   # allow trailing text (chart refs)

parsed = []
for chunk in stage_chunks:
    title, _, sbody = chunk.partition("\n")
    title = title.strip()
    slines = sbody.split("\n")
    intro_lines, pairs = [], []
    cur_q, cur_body = None, []
    seen_q = False
    for ln in slines:
        m = QHEAD.match(ln.strip())
        if m:
            if cur_q is not None:
                pairs.append((cur_q, "\n".join(cur_body).strip()))
            cur_q = f"{m.group(1)}. {m.group(2)}"
            trailing = m.group(3).strip()
            cur_body = [trailing] if trailing else []
            seen_q = True
        else:
            (cur_body if seen_q else intro_lines).append(ln)
    if cur_q is not None:
        pairs.append((cur_q, "\n".join(cur_body).strip()))
    parsed.append((title, "\n".join(intro_lines).strip(), pairs))


# --------------------------------------------------------------------------- #
# build the story
# --------------------------------------------------------------------------- #
story = []

# title block
story.append(Paragraph("🎬 MovieIQ — Predictive Analytics on Film Success", TITLE))
story.append(Paragraph("Project Documentation &amp; Written Answers", SUBT))
story.append(HRFlowable(width="100%", thickness=1.2, color=NAVY, spaceAfter=8))
story.append(Paragraph(inline(
    "**Success rule used throughout:** a movie is *successful* when its "
    "**revenue is greater than its budget** (`success = 1 if revenue > budget else 0`)."), BODY))
story.append(Paragraph(inline(
    "**Dataset:** `movies.csv` — 2,000 movies with columns "
    "`budget, revenue, popularity, runtime, vote_average, title, genres`."), BODY))
story.append(Paragraph(inline(
    "*Each numbered question from the project brief is shown in blue; our answer "
    "sits in the shaded box beneath it. Every chart and number is reproducible via* "
    "`python run_analysis.py`*.*"), INTRO))
story.append(Spacer(1, 6))

# stages
for title, intro, pairs in parsed:
    block = [stage_header(title)]
    if intro and pairs:                     # stage note only where there are Q&As
        block.append(Spacer(1, 4))
        block.append(Paragraph(inline(intro.replace("\n", " ")), INTRO))
    story.append(KeepTogether(block))
    story.append(Spacer(1, 6))
    if pairs:
        for q, body in pairs:
            qpair = [Paragraph(inline(q), QSTYLE), answer_box(render_body(body)),
                     Spacer(1, 9)]
            if len(body) < 900:
                story.append(KeepTogether(qpair))
            else:
                story.extend(qpair)
    else:                                   # e.g. Reflection: whole body in one box
        story.append(answer_box(render_body(intro)))
        story.append(Spacer(1, 9))
    story.append(Spacer(1, 4))


# --------------------------------------------------------------------------- #
# page furniture
# --------------------------------------------------------------------------- #
def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("DJ", 7.5)
    canvas.setFillColor(SOFT)
    canvas.drawString(2 * cm, 1.1 * cm,
                      "MovieIQ · Innovexis internship project")
    canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.4)
    canvas.line(2 * cm, 1.45 * cm, A4[0] - 2 * cm, 1.45 * cm)
    canvas.restoreState()


doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                        topMargin=1.6 * cm, bottomMargin=1.8 * cm,
                        title="MovieIQ — Project Documentation",
                        author="Innovexis internship project")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print("WROTE", OUT, os.path.getsize(OUT), "bytes")
print("stages parsed:", [(t, len(p)) for t, _, p in parsed])
