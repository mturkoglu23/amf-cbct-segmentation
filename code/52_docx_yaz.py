"""52_docx_yaz.py: makale/word_ara.html (51_word_cikti.py çıktısı) -> makale/AMF_manuscript.docx.
Dış bağımlılık yok: OOXML doğrudan yazılır (başlıklar, paragraflar, kalın/italik/alt-üst simge, vurgulu yer tutucular, tablolar, gömülü PNG şekiller).
A4, 2,54 cm kenar boşluğu, Times New Roman 12 pt, 1,5 satır aralığı."""
import os, re, struct, zipfile
from html.parser import HTMLParser
from xml.sax.saxutils import escape

M = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "makale")
import sys
GIR, CIK = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("word_ara.html", "AMF_manuscript.docx")
HTML = open(os.path.join(M, GIR), encoding="utf-8").read()
OUT = os.path.join(M, CIK)
EMU_CM = 360000; TEXT_W_CM = 15.9


def run(text, f):
    if not text: return ""
    rp = ""
    if "b" in f: rp += "<w:b/>"
    if "i" in f: rp += "<w:i/>"
    if "ph" in f: rp += '<w:highlight w:val="yellow"/>'
    if "sub" in f: rp += '<w:vertAlign w:val="subscript"/>'
    elif "sup" in f: rp += '<w:vertAlign w:val="superscript"/>'
    if "small" in f: rp += '<w:sz w:val="18"/><w:szCs w:val="18"/>'
    return f'<w:r>{"<w:rPr>" + rp + "</w:rPr>" if rp else ""}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


class P(HTMLParser):
    def __init__(s):
        super().__init__(); s.body = []; s.runs = []; s.fmt = []; s.pstyle = None; s.align = None
        s.table = None; s.row = None; s.cell = None; s.inlist = []; s.images = []; s.skip = 0; s.oln = 0

    def flags(s): return set(s.fmt)

    def flush(s):
        if s.cell is not None: return
        txt = "".join(s.runs)
        if txt.strip():
            ppr = ""
            if s.pstyle: ppr += f'<w:pStyle w:val="{s.pstyle}"/>'
            if s.align: ppr += f'<w:jc w:val="{s.align}"/>'
            s.body.append(f'<w:p>{"<w:pPr>" + ppr + "</w:pPr>" if ppr else ""}{txt}</w:p>')
        s.runs = []

    def handle_starttag(s, tag, a):
        a = dict(a)
        if tag in ("style", "head", "title"): s.skip += 1; return
        if tag in ("h1", "h2", "h3", "h4"):
            s.flush(); s.pstyle = {"h1": "Title", "h2": "Heading1", "h3": "Heading2", "h4": "Heading3"}[tag]
        elif tag == "p":
            s.flush(); cl = a.get("class", "")
            s.align = "center" if cl in ("eq", "fig") else None
        elif tag in ("ul", "ol"): s.flush(); s.inlist.append(tag); s.oln = 0
        elif tag == "li":
            s.flush(); s.oln += 1
            s.runs.append(run("• " if s.inlist and s.inlist[-1] == "ul" else f"{s.oln}. ", set()))
        elif tag in ("b", "strong"): s.fmt.append("b")
        elif tag in ("i", "em"): s.fmt.append("i")
        elif tag in ("sub", "sup"): s.fmt.append(tag)
        elif tag == "span" and a.get("class") == "ph": s.fmt.append("ph")
        elif tag == "br": s.runs.append("<w:r><w:br/></w:r>")
        elif tag == "table": s.flush(); s.table = []
        elif tag == "tr": s.row = []
        elif tag in ("td", "th"): s.cell = []; s.runs = []; s.fmt.append("small"); s.th = tag == "th"
        elif tag == "img": s.runs.append(s.image(a["src"]))

    def handle_endtag(s, tag):
        if tag in ("style", "head", "title"): s.skip -= 1; return
        if tag in ("h1", "h2", "h3", "h4"): s.flush(); s.pstyle = None
        elif tag == "p": s.flush(); s.align = None
        elif tag == "li": s.flush()
        elif tag in ("ul", "ol"): s.flush(); s.inlist.pop()
        elif tag in ("b", "strong", "i", "em", "sub", "sup") or (tag == "span" and "ph" in s.fmt):
            key = {"strong": "b", "em": "i", "span": "ph"}.get(tag, tag)
            if key in s.fmt: s.fmt.reverse(); s.fmt.remove(key); s.fmt.reverse()
        elif tag in ("td", "th"):
            if "small" in s.fmt: s.fmt.remove("small")
            txt = "".join(s.runs); s.runs = []
            if s.th: txt = txt.replace("<w:rPr>", "<w:rPr><w:b/>").replace('<w:r><w:t', '<w:r><w:rPr><w:b/></w:rPr><w:t')
            s.row.append(txt); s.cell = None
        elif tag == "tr": s.table.append(s.row); s.row = None
        elif tag == "table": s.body.append(s.tbl(s.table)); s.table = None

    def handle_data(s, d):
        if s.skip: return
        d = re.sub(r"\s+", " ", d)
        if s.cell is None and not s.runs and not d.strip(): return
        s.runs.append(run(d, s.flags()))

    def image(s, src):
        p = src.replace("file:///", "")
        data = open(p, "rb").read(); w, h = struct.unpack(">II", data[16:24])
        n = len(s.images) + 1; rid = f"rIdImg{n}"; s.images.append((f"media/image{n}.png", data, rid))
        cx = int(TEXT_W_CM * EMU_CM); cy = int(cx * h / w)
        return (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
                f'<wp:docPr id="{n}" name="Figure {n}"/><a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
                f'<pic:nvPicPr><pic:cNvPr id="{n}" name="image{n}.png"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
                f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')

    def tbl(s, rows):
        nc = max(len(r) for r in rows); tw = int(TEXT_W_CM / 2.54 * 1440); cw = tw // nc
        b = '<w:tblBorders>' + "".join(f'<w:{e} w:val="single" w:sz="4" w:color="808080"/>' for e in ("top", "left", "bottom", "right", "insideH", "insideV")) + '</w:tblBorders>'
        x = [f'<w:tbl><w:tblPr><w:tblW w:w="{tw}" w:type="dxa"/>{b}<w:tblLayout w:type="autofit"/><w:tblCellMar><w:left w:w="57" w:type="dxa"/><w:right w:w="57" w:type="dxa"/></w:tblCellMar></w:tblPr>',
             "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{cw}"/>' for _ in range(nc)) + "</w:tblGrid>"]
        for i, r in enumerate(rows):
            x.append("<w:tr>" + ('<w:trPr><w:tblHeader/></w:trPr>' if i == 0 else ""))
            for c in r + [""] * (nc - len(r)):
                shade = '<w:shd w:val="clear" w:color="auto" w:fill="EFEFEF"/>' if i == 0 else ""
                x.append(f'<w:tc><w:tcPr><w:tcW w:w="{cw}" w:type="dxa"/>{shade}</w:tcPr><w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>{c}</w:p></w:tc>')
            x.append("</w:tr>")
        x.append("</w:tbl><w:p/>")
        return "".join(x)


p = P(); p.feed(HTML); p.flush()
NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"')
sect = '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="708" w:footer="708" w:gutter="0"/><w:lnNumType w:countBy="1" w:restart="continuous"/></w:sectPr>'
doc = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {NS}><w:body>{"".join(p.body)}{sect}</w:body></w:document>'
font = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"/>'
def hst(i, name, sz, extra=""):
    return (f'<w:style w:type="paragraph" w:styleId="{i}"><w:name w:val="{name}"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>'
            f'<w:pPr><w:keepNext/><w:spacing w:before="240" w:after="120"/>{extra}</w:pPr><w:rPr><w:b/><w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/></w:rPr></w:style>')
styles = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
          f'<w:docDefaults><w:rPrDefault><w:rPr>{font}<w:sz w:val="24"/><w:szCs w:val="24"/><w:lang w:val="en-GB"/></w:rPr></w:rPrDefault>'
          f'<w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="360" w:lineRule="auto"/><w:jc w:val="both"/></w:pPr></w:pPrDefault></w:docDefaults>'
          f'<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>'
          + hst("Title", "Title", 32, '<w:jc w:val="center"/><w:outlineLvl w:val="0"/>') + hst("Heading1", "heading 1", 28, '<w:outlineLvl w:val="0"/>')
          + hst("Heading2", "heading 2", 24, '<w:outlineLvl w:val="1"/>') + hst("Heading3", "heading 3", 24, '<w:outlineLvl w:val="2"/>').replace("<w:b/>", "<w:b/><w:i/>")
          + '</w:styles>')
rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        + "".join(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{t}"/>' for t, _, rid in p.images)
        + '</Relationships>')
ct = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
      '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'
      '<Default Extension="png" ContentType="image/png"/>'
      '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
      '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>')
root = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("[Content_Types].xml", ct); z.writestr("_rels/.rels", root); z.writestr("word/document.xml", doc)
    z.writestr("word/styles.xml", styles); z.writestr("word/_rels/document.xml.rels", rels)
    for t, data, _ in p.images: z.writestr("word/" + t, data)
print(OUT, "paragraf/tablo:", len(p.body), "resim:", len(p.images))
