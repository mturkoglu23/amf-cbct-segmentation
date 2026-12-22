"""51_word_cikti.py: makale/manuscript_draft.md -> Word için ara HTML dosyaları.
- Ana metin (word_ara.html): ana tablolar ve şekiller, metinde ilk atıf yapıldıkları paragrafın hemen arkasına yerleştirilir.
- Ek dosya (word_ara_ek.html): "Supplementary material" bölümü (Tablo S1–S10).
Denklemler HTML alt/üst simgeleriyle yazılır; iç durum satırı çıkarılır. DOCX'e çevirme: 52_docx_yaz.py."""
import os, re, markdown

M = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "makale")
src = open(os.path.join(M, "manuscript_draft.md"), encoding="utf-8").read()
m = re.search(r"\*(?:Working title|Title):\*\s*(.+)", src); title = m.group(1).strip() if m else "Manuscript"

# ---------- bölümlere ayır ----------
def bolum(bas, son):
    i = src.index(bas); j = src.index(son, i + 1) if son else len(src)
    return src[i:j]
govde = bolum("## Title page" if "## Title page" in src else "## Abstract", "## Figure legends")
lejant = bolum("## Figure legends", "## Tables")
tablolar = bolum("## Tables", "## Supplementary material")
ek = bolum("## Supplementary material", "## References")
kaynak = bolum("## References", None)
temiz = lambda t: re.sub(r"\n---\s*\n", "\n", t).strip()
govde, lejant, tablolar, ek, kaynak = map(temiz, (govde, lejant, tablolar, ek, kaynak))

# tablo blokları: "**Table X.**" ile başlayan, bir sonrakine kadar
TB = {}
for blk in re.split(r"\n(?=\*\*Table )", tablolar.split("\n", 1)[1].strip()):
    k = re.match(r"\*\*Table (\w+)\.", blk).group(1); TB[k] = blk.strip()
# şekil blokları
FIG = {1: "Fig1_problem_schematic.png", 2: "Fig2_dataset.png", 3: "Fig2_framework.png", 4: "Fig3_paired_dice_cv.png",
       5: "Fig4_training_curves.png", 6: "Fig5_locked_test.png", 7: "Fig6_qualitative.png"}
FB = {}
for blk in re.split(r"\n(?=\*\*Fig\. )", lejant.split("\n", 1)[1].strip()):
    n = int(re.match(r"\*\*Fig\. (\d+)\.", blk).group(1))
    p = os.path.join(M, "sekiller", FIG[n]).replace("\\", "/")
    FB[n] = f'<p class="fig"><img src="file:///{p}" width="620"></p>\n\n{blk.strip()}'

# ---------- ilk atıf paragrafının arkasına yerleştir ----------
paras = govde.split("\n\n"); ek_sonra = {i: [] for i in range(len(paras))}
def ilk(desen):
    # (paragraf indeksi, paragraf içindeki ilk atıf konumu); aynı paragraftaki öğeler atıf sırasıyla yerleşir
    for i, p in enumerate(paras):
        m = None if p.lstrip().startswith("#") else re.search(desen, p)
        if m: return i, m.start()
    return None, 0
yerlesim = []
for k in TB:                       # Table 1, 2, 3, 4a, 4b, 5, 6a, 6b
    num, harf = re.match(r"(\d+)([a-z]?)", k).groups()
    desen = rf"Tables? {num}{harf}\b" if harf else rf"Tables? {num}(?![0-9])"
    i, pos = ilk(desen)
    if i is None and harf: i, pos = ilk(rf"Tables? {num}[a-z]?\b")
    yerlesim.append((i, pos, f"T{k}", TB[k]))
for n in sorted(FB):
    i, pos = ilk(rf"Figs?\. {n}\b"); yerlesim.append((i, pos, f"F{n}", FB[n]))
eksik = [ad for i, _, ad, _ in yerlesim if i is None]
if eksik: raise SystemExit("Metinde atfı bulunamayan öğeler: " + ", ".join(eksik))
yerlesim.sort(key=lambda t: (t[0], t[1]))
for i, _, ad, blk in yerlesim: ek_sonra[i].append(blk)
govde = "\n\n".join(p + "".join("\n\n" + b for b in ek_sonra[i]) for i, p in enumerate(paras))
ana = govde + "\n\n" + kaynak
print("Yerleşim:", ", ".join(f"{ad}→paragraf {i}" for i, _, ad, _ in yerlesim))

# ---------- denklemler ----------
pA, pM, qC, qA = "<i>p</i><sup>A</sup><sub>AMF</sub>", "<i>p</i><sup>A</sup><sub>MF</sub>", "<i>q</i><sup>B</sup><sub>cx</sub>", "<i>q</i><sup>B</sup><sub>AMF</sub>"
DISP = [("mathcal{L}_{\\text{MIL}} = \\frac{1}{K}",
         "ℒ<sub>MIL</sub> = (1/<i>K</i>) Σ<sub><i>k</i>=1…<i>K</i></sub> −log( max<sub><i>v</i>∈<i>C</i><sub><i>k</i></sub></sub> <i>p</i><sub>AMF</sub>(<i>v</i>) )"),
        ("P_{\\text{fx}} = \\tfrac{1}{2}",
         f"<i>P</i><sub>fx</sub> = ½ ({pA} + {pM} + {qC}),&nbsp;&nbsp;&nbsp;&nbsp;<i>P</i><sub>AMF</sub> = ½ ({pA} + {qA})"),
        ("F1_{\\text{comp}} = \\frac{2D}",
         "<i>F</i>1<sub>comp</sub> = 2<i>D</i> / (<i>D</i> + <i>FP</i> + <i>G</i>)")]
def disp(mt):
    body = mt.group(1)
    for i, (key, html) in enumerate(DISP, 1):
        if key in body: return f'\n<p class="eq">{html}&nbsp;&nbsp;&nbsp;&nbsp;({i})</p>\n'
    raise SystemExit("Tanınmayan ayrık denklem: " + body[:60])
def tex(s):
    s = s.replace("\\!", "").replace("\\,", " ").replace("\\big", "").replace("\\Big", "")
    s = s.replace("\\dots", "…").replace("\\ge", "≥").replace("\\le", "≤").replace("\\lambda", "λ").replace("\\max", "max")
    s = re.sub(r"\\mathcal\{L\}", "ℒ", s); s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    for _ in range(3):
        s = re.sub(r"\^\{([^{}]*)\}", r"<sup>\1</sup>", s); s = re.sub(r"_\{([^{}]*)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^(\w)", r"<sup>\1</sup>", s); s = re.sub(r"_(\w)", r"<sub>\1</sub>", s)
    s = re.sub(r"(?<![<\w/])([A-Za-z])(?![\w>])", r"<i>\1</i>", s)
    # ağ üst simgeleri (A, B) ayrık denklemlerle tutarlı olarak dik yazılır; F1 ve 2D gibi gösterimler italik değişkenle
    s = s.replace("<sup><i>A</i></sup>", "<sup>A</sup>").replace("<sup><i>B</i></sup>", "<sup>B</sup>")
    s = re.sub(r"^F1<sub>", "<i>F</i>1<sub>", s); s = re.sub(r"(?<![\w>])2D(?![\w<])", "2<i>D</i>", s)
    if s.strip() == "FP": s = "<i>FP</i>"
    if re.fullmatch(r"[\d<>/sup\-]+", s): s = s.replace("-", "−")
    if "\\" in s: raise SystemExit("Dönüştürülemeyen satır içi LaTeX: " + s)
    return s
def isle(t):
    t = re.sub(r"\$\$\s*(.+?)\s*\$\$", disp, t, flags=re.S)
    t = re.sub(r"\$([^$\n]+?)\$", lambda mt: tex(mt.group(1)), t)
    t = re.sub(r"\[(VALUE NEEDED|AUTHOR DECISION|AUTHOR CHECK|EKSİK|Hocam)([^\]]*)\]", r'<span class="ph">[\1\2]</span>', t)
    return markdown.markdown(t, extensions=["tables", "extra", "sane_lists"])

css = """body{font-family:'Times New Roman';font-size:12pt;line-height:1.5}
h1{font-size:16pt;text-align:center} h2{font-size:14pt;margin-top:18pt} h3{font-size:12pt} h4{font-size:12pt;font-style:italic}
table{border-collapse:collapse;font-size:9pt;margin:6pt 0} th,td{border:1px solid #808080;padding:2pt 4pt;vertical-align:top}
th{background:#f0f0f0} p.eq{text-align:center} p.fig{text-align:center} .ph{background:yellow}"""
def yaz(ad, baslik, md):
    html = f'<html><head><meta charset="utf-8"><style>{css}</style></head><body><h1>{baslik}</h1>\n{isle(md)}</body></html>'
    open(os.path.join(M, ad), "w", encoding="utf-8").write(html)
yaz("word_ara.html", title, ana)
yaz("word_ara_ek.html", "Supplementary material — " + title, ek.split("\n", 1)[1])
print("tamam")
