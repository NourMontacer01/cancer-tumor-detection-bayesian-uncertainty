r"""
==============================================================================
FICHIER : rapport/pdf_commun.py          RÔLE : la boîte à outils des deux PDF

EN UNE PHRASE
  Les briques communes pour fabriquer de beaux PDF : styles, tableaux, figures.

CE QU'ON Y TROUVE
  - Les STYLES : polices (Arial pour le texte, Consolas pour le code), couleurs, tailles.
  - La classe Document, qui empile les éléments dans l'ordre :
       h1() / h2()  titres          p()       paragraphe       puces()   liste
       tableau()    tableau numéroté          figure()  image numérotée avec légende
       encadre()    encadré coloré            code()    bloc de code
       construire() écrit le fichier PDF, avec numéros de page.
  - pct() et nb() : écrivent les nombres à la française (virgule décimale, « % »).

POUR COMPRENDRE
  REPORTLAB ...... bibliothèque Python qui fabrique des PDF à partir de code.

UTILISÉ PAR : rapport_scientifique.py et doc_technique.py
==============================================================================
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether,
                                PageTemplate, Paragraph, Preformatted, Spacer, Table, TableStyle)

RACINE = Path(__file__).resolve().parent.parent
POLICES = Path(r"C:\Windows\Fonts")
pdfmetrics.registerFont(TTFont("Arial", str(POLICES / "arial.ttf")))
pdfmetrics.registerFont(TTFont("Arial-Bold", str(POLICES / "arialbd.ttf")))
pdfmetrics.registerFont(TTFont("Arial-Italic", str(POLICES / "ariali.ttf")))
pdfmetrics.registerFont(TTFont("Arial-BoldItalic", str(POLICES / "arialbi.ttf")))
pdfmetrics.registerFont(TTFont("Consolas", str(POLICES / "consola.ttf")))
registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic", boldItalic="Arial-BoldItalic")

ENCRE = colors.HexColor("#1f2933")
ACCENT = colors.HexColor("#1d4e89")
DOUX = colors.HexColor("#eef3f9")
ALERTE = colors.HexColor("#fff6e0")
TRAIT_ALERTE = colors.HexColor("#d9a400")
GRIS = colors.HexColor("#6b7785")
FOND_CODE = colors.HexColor("#f4f5f7")
LARGEUR = 16.4 * cm

_b = dict(fontName="Arial", textColor=ENCRE)
S = {
    "titre": ParagraphStyle("titre", fontName="Arial-Bold", fontSize=20, leading=25, textColor=ACCENT, spaceAfter=6),
    "sous": ParagraphStyle("sous", fontName="Arial", fontSize=11.5, leading=15, textColor=GRIS, spaceAfter=3),
    "h1": ParagraphStyle("h1", fontName="Arial-Bold", fontSize=14.5, leading=18, textColor=ACCENT, spaceBefore=8, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="Arial-Bold", fontSize=11.5, leading=15, textColor=ENCRE, spaceBefore=8, spaceAfter=3),
    "p": ParagraphStyle("p", fontSize=10, leading=14, alignment=TA_JUSTIFY, spaceAfter=5, **_b),
    "puce": ParagraphStyle("puce", fontSize=10, leading=13.6, leftIndent=14, bulletIndent=3, spaceAfter=2, **_b),
    "formule": ParagraphStyle("formule", fontSize=10.5, leading=16, alignment=TA_CENTER, spaceBefore=2, spaceAfter=6, **_b),
    "cell": ParagraphStyle("cell", fontSize=8.6, leading=11, **_b),
    "cellg": ParagraphStyle("cellg", fontName="Arial-Bold", fontSize=8.6, leading=11, textColor=colors.white),
    "code": ParagraphStyle("code", fontName="Consolas", fontSize=8, leading=10.2, textColor=ENCRE),
    "legende": ParagraphStyle("legende", fontName="Arial-Italic", fontSize=8.6, leading=11, textColor=GRIS,
                              alignment=TA_CENTER, spaceAfter=8),
    "resume": ParagraphStyle("resume", fontSize=9.6, leading=13.4, alignment=TA_JUSTIFY, **_b),
    "petit": ParagraphStyle("petit", fontSize=8.5, leading=11, textColor=GRIS, fontName="Arial"),
    "toc": ParagraphStyle("toc", fontSize=10, leading=14, **_b),
}


class Document:
    def __init__(self):
        self.story = []
        self.num_figure = 0
        self.num_tableau = 0

    def h1(self, t):
        self.story += [CondPageBreak(4.5 * cm), Paragraph(t, S["h1"])]

    def h2(self, t):
        self.story += [CondPageBreak(3 * cm), Paragraph(t, S["h2"])]

    def p(self, t):
        self.story.append(Paragraph(t, S["p"]))

    def f(self, t):
        self.story.append(Paragraph(t, S["formule"]))

    def puces(self, items):
        for it in items:
            self.story.append(Paragraph(it, S["puce"], bulletText="•"))
        self.story.append(Spacer(1, 3))

    def espace(self, h=6):
        self.story.append(Spacer(1, h))

    def code(self, src):
        t = Table([[Preformatted(src.strip("\n"), S["code"])]], colWidths=[LARGEUR])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), FOND_CODE),
                               ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#d5d9de")),
                               ("LEFTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 5),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        self.story += [t, Spacer(1, 6)]

    def encadre(self, titre, texte, alerte=False):
        t = Table([[[Paragraph(f"<b>{titre}</b>", S["p"]), Paragraph(texte, S["p"])]]], colWidths=[LARGEUR])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), ALERTE if alerte else DOUX),
                               ("LINEBEFORE", (0, 0), (0, -1), 3, TRAIT_ALERTE if alerte else ACCENT),
                               ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                               ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
        self.story += [KeepTogether(t), Spacer(1, 6)]

    def tableau(self, entetes, lignes, largeurs, legende=None, gras_lignes=()):
        donnees = [[Paragraph(h, S["cellg"]) for h in entetes]]
        donnees += [[Paragraph(str(c), S["cell"]) for c in l] for l in lignes]
        t = Table(donnees, colWidths=[w * cm for w in largeurs], repeatRows=1)
        st = [("BACKGROUND", (0, 0), (-1, 0), ACCENT), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
              ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#c9d1da")),
              ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
              ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
        for i in range(1, len(donnees)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f6f8fa")))
        t.setStyle(TableStyle(st))
        bloc = [t]
        if legende:
            self.num_tableau += 1
            bloc.append(Paragraph(f"Tableau {self.num_tableau} – {legende}", S["legende"]))
        else:
            bloc.append(Spacer(1, 8))
        self.story.append(KeepTogether(bloc))

    def figure(self, chemin, legende, largeur_cm=15.5):
        chemin = Path(chemin)
        if not chemin.exists():
            self.encadre("Figure manquante", f"{chemin.name} n'a pas été produite.", alerte=True)
            return
        img = Image(str(chemin))
        ratio = img.imageHeight / img.imageWidth
        img.drawWidth = largeur_cm * cm
        img.drawHeight = largeur_cm * cm * ratio
        if img.drawHeight > 19 * cm:                      # garde-fou : pas plus haut que la page
            img.drawHeight = 19 * cm
            img.drawWidth = 19 * cm / ratio
        self.num_figure += 1
        self.story.append(KeepTogether([img, Paragraph(f"Figure {self.num_figure} – {legende}", S["legende"])]))

    def construire(self, sortie, titre, pied):
        def sur_page(canvas, doc):
            canvas.saveState()
            if doc.page > 1:
                canvas.setFont("Arial", 8)
                canvas.setFillColor(GRIS)
                canvas.drawString(2.3 * cm, 1.3 * cm, pied)
                canvas.drawRightString(A4[0] - 2.3 * cm, 1.3 * cm, str(doc.page))
                canvas.setStrokeColor(colors.HexColor("#d5d9de"))
                canvas.setLineWidth(0.4)
                canvas.line(2.3 * cm, 1.65 * cm, A4[0] - 2.3 * cm, 1.65 * cm)
            else:
                canvas.setFillColor(ACCENT)
                canvas.rect(0, A4[1] - 1.0 * cm, A4[0], 1.0 * cm, stroke=0, fill=1)
            canvas.restoreState()

        doc = BaseDocTemplate(str(sortie), pagesize=A4, leftMargin=2.3 * cm, rightMargin=2.3 * cm,
                              topMargin=1.9 * cm, bottomMargin=2.2 * cm, title=titre, author="Nour Montacer")
        doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin,
                                                                 doc.width, doc.height)], onPage=sur_page)])
        doc.build(self.story)
        print("PDF :", Path(sortie).name)


def pct(x, d=1):
    return f"{100 * x:.{d}f} %".replace(".", ",")


def nb(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")
