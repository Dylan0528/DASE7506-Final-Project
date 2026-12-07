"""Build the IEEE-style report from template_t.docx (strict-OOXML namespaces
already normalised) by reusing the template's own page setup and styles."""

from __future__ import annotations

import copy
import sys

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

TEMPLATE = "template_t.docx"


class Report:
    def __init__(self, template=TEMPLATE):
        self.doc = docx.Document(template)
        body = self.doc.element.body
        sectprs = body.xpath("./w:sectPr | ./w:p/w:pPr/w:sectPr")
        # keep the first (1-column title block) and the 2-column body section
        self.one_col = copy.deepcopy(sectprs[0])
        two = None
        for s in sectprs:
            cols = s.find(qn("w:cols"))
            if cols is not None and cols.get(qn("w:num")) == "2":
                two = copy.deepcopy(s)
        assert two is not None, "no two-column sectPr in template"
        self.two_col = two
        self.body_sectpr = body.xpath("./w:sectPr")[0]

        for child in list(body):
            if child is self.body_sectpr:
                continue
            body.remove(child)

        # body-level section keeps the two-column geometry and its margins
        body.remove(self.body_sectpr)
        body.append(copy.deepcopy(self.two_col))
        self.body_sectpr = body.xpath("./w:sectPr")[0]

        self._section_closed = False

    # ------------------------------------------------------------------ #
    def _insert_before_sectpr(self, el):
        self.body_sectpr.addprevious(el)

    def close_title_section(self):
        """End the full-width (1-column) title/author block."""
        if self._section_closed:
            return
        p = self.doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p._p.get_or_add_pPr().append(copy.deepcopy(self.one_col))
        self._section_closed = True

    def par(self, text="", style=None, align=None, bold=False, italic=False,
            size=None, space_before=None, space_after=None, indent=None):
        p = self.doc.add_paragraph(style=style) if style else self.doc.add_paragraph()
        if align == "c":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif align == "j":
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif align == "l":
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        if text:
            self._add_runs(p, text, bold, italic, size)
        if space_before is not None:
            p.paragraph_format.space_before = Pt(space_before)
        if space_after is not None:
            p.paragraph_format.space_after = Pt(space_after)
        if indent is not None:
            p.paragraph_format.first_line_indent = indent
        return p

    @staticmethod
    def _add_runs(p, text, bold=False, italic=False, size=None):
        """Supports **bold**, *italic* and $math$ spans."""
        import re
        tokens = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|\$[^$]+\$)", text)
        for tok in tokens:
            if not tok:
                continue
            b, i, m = bold, italic, False
            t = tok
            if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
                t, b = tok[2:-2], True
            elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
                t, i = tok[1:-1], True
            elif tok.startswith("$") and tok.endswith("$") and len(tok) > 2:
                t, i = tok[1:-1], True
                m = True
            r = p.add_run(t)
            r.bold, r.italic = b, i
            if m:
                r.font.name = "Cambria Math"
                r.font.size = Pt(9.5)
            if size is not None:
                r.font.size = Pt(size)
        return p

    def heading(self, text, level=1):
        style = {1: "Heading1", 2: "Heading2", 3: "Heading3", 4: "Heading4", 5: "Heading5"}[level]
        p = self.doc.add_paragraph(style=style)
        r = p.add_run(text)
        return p

    def bullets(self, items):
        for it in items:
            self.par(it, style="bulletlist")

    def figure(self, path, caption, width_cm=8.2):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(path, width=Cm(width_cm))
        c = self.doc.add_paragraph(style="figurecaption")
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._caption_runs(c, caption)
        return c

    # ------------------------------------------------------------------ #
    # Full-width (two-column-spanning) floats live in their own continuous
    # sections, which is how Word represents a wide figure inside a
    # two-column layout.
    # ------------------------------------------------------------------ #
    def _sect_par(self, sectpr):
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        el = copy.deepcopy(sectpr)
        for t in el.xpath("./w:type"):
            el.remove(t)
        el.append(el.makeelement(qn("w:type"), {qn("w:val"): "continuous"}))
        p._p.get_or_add_pPr().append(el)
        return p

    def wide_figure(self, path, caption, width_cm=17.2):
        """A figure spanning both columns, in its own continuous 1-column section."""
        self._sect_par(self.two_col)      # ends the running 2-column section
        self.figure(path, caption, width_cm=width_cm)
        self._sect_par(self.one_col)      # ends the 1-column section
        return self


    def _caption_runs(self, p, caption):
        """'Fig. 1.  text' -> label bold-free small caps look."""
        import re
        m = re.match(r"^(TABLE\s+[IVX0-9]+\.?|Fig\.\s*\d+\.)\s*(.*)$", caption)
        if m:
            r = p.add_run(m.group(1) + " ")
            r.bold = False
            r.font.size = Pt(7.5)
            r2 = p.add_run(m.group(2))
            r2.font.size = Pt(7.5)
        else:
            r = p.add_run(caption)
            r.font.size = Pt(7.5)

    def table(self, header, rows, caption=None, widths=None, font=7.5,
              align=None, note=None):
        if caption:
            cp = self.doc.add_paragraph(style="table head")
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cp.paragraph_format.keep_with_next = True
            self._caption_runs(cp, caption)
        t = self.doc.add_table(rows=len(rows) + 1, cols=len(header))
        self._three_line(t, len(rows) + 1)
        for j, h in enumerate(header):
            cell = t.cell(0, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.style = self.doc.styles["table col head"]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(h)
            r.font.size = Pt(font)
            r.bold = True
        for i, row in enumerate(rows, start=1):
            for j, v in enumerate(row):
                cell = t.cell(i, j)
                cell.text = ""
                p = cell.paragraphs[0]
                p.style = self.doc.styles["table copy"]
                p.alignment = (WD_ALIGN_PARAGRAPH.CENTER if (align is None or align[j] == "c")
                               else WD_ALIGN_PARAGRAPH.LEFT)
                self._add_runs(p, str(v), size=font)
        # Keep the float atomic: no row may break across a column, and every
        # row but the last is tied to the one below it, so Word moves the whole
        # table (with its caption) instead of spilling two rows into the next
        # column. Without this a short caption can split a table in half.
        for i, row in enumerate(t.rows):
            trPr = row._tr.get_or_add_trPr()
            if not trPr.xpath("./w:cantSplit"):
                trPr.append(trPr.makeelement(qn("w:cantSplit"), {}))
            if i < len(t.rows) - 1:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        p.paragraph_format.keep_with_next = True
        if widths:
            t.alignment = WD_ALIGN_PARAGRAPH.CENTER
            t.autofit = False
            tblPr = t._tbl.tblPr
            for old in tblPr.xpath("./w:tblW"):
                tblPr.remove(old)
            total = int(round(sum(widths) * 567))
            tw = tblPr.makeelement(qn("w:tblW"), {qn("w:w"): str(total), qn("w:type"): "dxa"})
            tblPr.append(tw)
            for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
                gc.set(qn("w:w"), str(int(round(w * 567))))
            for j, w in enumerate(widths):
                for row in t.rows:
                    row.cells[j].width = Cm(w)
        if note:
            np_ = self.doc.add_paragraph(style="table footnote")
            np_.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            r = np_.add_run(note)
            r.font.size = Pt(7)
        return t

    @staticmethod
    def _three_line(t, n_rows):
        """IEEE booktabs look: rule above, below header, below table."""
        tblPr = t._tbl.tblPr
        borders = tblPr.makeelement(qn("w:tblBorders"), {})
        for edge, sz in (("top", 8), ("bottom", 8), ("left", 0), ("right", 0),
                         ("insideH", 0), ("insideV", 0)):
            el = borders.makeelement(qn("w:" + edge), {qn("w:val"): "single" if sz else "none",
                                                       qn("w:sz"): str(sz),
                                                       qn("w:space"): "0",
                                                       qn("w:color"): "000000"})
            borders.append(el)
        tblPr.append(borders)
        # rule under the header row
        for cell in t.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            b = tcPr.makeelement(qn("w:tcBorders"), {})
            b.append(b.makeelement(qn("w:bottom"), {qn("w:val"): "single",
                                                    qn("w:sz"): "4", qn("w:space"): "0",
                                                    qn("w:color"): "000000"}))
            tcPr.append(b)

    def equation(self, text, number=None):
        p = self.doc.add_paragraph(style="equation")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        r.font.name = "Cambria Math"
        r.font.size = Pt(9.5)
        if number:
            p.add_run("\t(" + str(number) + ")")
        return p

    def strip_preprint_notice(self):
        """Drop the template's placeholder copyright line from the page footer.

        The IEEE template ships `XXX-X-XXXX-XXXX-X/XX/$XX.00 ©20XX IEEE` in the
        first-page footer of every section. It is a camera-ready artefact, not
        part of the submission, so the runs that carry it are removed here.
        """
        for sec in self.doc.sections:
            for footer in (sec.first_page_footer, sec.footer):
                try:
                    if footer.is_linked_to_previous:
                        continue
                except Exception:
                    pass
                for p in footer.paragraphs:
                    for run in list(p.runs):
                        if "20XX" in run.text or "XXX-X-XXXX" in run.text:
                            run._r.getparent().remove(run._r)
        return self

    def save(self, path):
        self.doc.save(path)
        return path
