from docx import Document
from docx.shared import Pt, Cm, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import pandas as pd
import io
import os
import re
import warnings

def format_ci(df, lower_col, upper_col, name=None, decimals=3):
    """
    Replace two numeric bound columns with one interval column
    """
    name = name or f"{lower_col}_{upper_col}"
    text = [
        f"[{a:,.{decimals}f},\u00a0{b:,.{decimals}f}]" if pd.notnull(a) and pd.notnull(b) else ""
        for a, b in zip(df[lower_col], df[upper_col])
    ]
    out = df.copy()
    out.insert(out.columns.get_loc(lower_col), name, text)
    return out.drop(columns=[lower_col, upper_col])


def _fmt_num(x, decimals=2, leading_zero=True):
    """Format a number, leading_zero=False, e.g. 0.693 -> .693"""
    s = f"{x:,.{decimals}f}"
    if not leading_zero:
        if s.startswith("0."):
            s = s[1:]
        elif s.startswith("-0."):
            s = "-" + s[2:]
    return s


def metric_columns(df, label, keys, value="mean", lower="ci_lower", upper="ci_upper",
                   stat="M", ci_label="95% CI", decimals=2, layout="columns",
                   leading_zero=True):
    """
    Turn one metric's results (one row per condition) into the columns it contributes to a multi-metric table
    """
    d = df.set_index(keys)
    num = lambda x: _fmt_num(x, decimals, leading_zero)
    est, ci = [], []
    for v, a, b in zip(d[value], d[lower], d[upper]):
        ok = pd.notnull(v)
        est.append(num(v) if ok else None)
        ci.append(f"[{num(a)},\u00a0{num(b)}]" if ok and pd.notnull(a) and pd.notnull(b) else None)

    stat_head = f"*{stat}*"
    if layout == "columns":
        heads, cols = [(label, stat_head), (label, ci_label)], [est, ci]
    elif layout in ("inline", "stacked"):
        sep = "\u00a0" if layout == "inline" else "\n"
        both = [None if e is None else (e if c is None else f"{e}{sep}{c}")
                for e, c in zip(est, ci)]
        heads, cols = [(label, f"{stat_head} [{ci_label}]")], [both]
    else:
        raise ValueError("layout must be 'columns', 'inline' or 'stacked'")

    out = pd.DataFrame({i: c for i, c in enumerate(cols)}, index=d.index)
    out.attrs["heads"] = heads
    return out


def combine_metrics(blocks, order=None, n_from=None, n_col="n_samples", missing="\u2014"):
    """
    Join the blocks made by `metric_columns` into one wide table.
    """
    keys = list(blocks[0].index.names)
    heads, parts, k = [], [], 0
    for b in blocks:
        if list(b.index.names) != keys:
            raise ValueError("all blocks must be built with the same `keys`")
        parts.append(b.set_axis(range(k, k + b.shape[1]), axis=1))
        heads += b.attrs["heads"]
        k += b.shape[1]
    wide = pd.concat(parts, axis=1).astype(object)
    wide = wide.where(wide.notna(), missing)
    if n_from is not None:
        wide[k] = n_from.set_index(keys)[n_col].reindex(wide.index)
        heads.append(n_col)
    wide = wide.reset_index()

    order = order or {}
    sort_cols = []
    for key in keys:
        if key in order:
            rank = {v: i for i, v in enumerate(order[key])}
            wide[f"__{key}"] = wide[key].map(lambda v: rank.get(v, len(rank)))
        else:
            wide[f"__{key}"] = wide[key]
        sort_cols.append(f"__{key}")
    wide = (wide.sort_values(sort_cols, kind="stable")
                .drop(columns=sort_cols).reset_index(drop=True))
    wide.columns = pd.Index(keys + heads, tupleize_cols=False)
    return wide


# Italicize stats symbols
DEFAULT_ITALIC_HEADERS = {"M", "SD", "SE", "n", "N", "p", "t", "F", "r", "d"}


class WordTableFormatter:
    def __init__(self, labels=None, italic_headers=None):
        """
        labels         : {raw value: display label}, applied to column headers and text cells (e.g. RAG_LABELS plus column-name labels).
        italic_headers : header labels to set in italics.
        """
        self.labels = dict(labels or {})
        self.italic_headers = set(DEFAULT_ITALIC_HEADERS if italic_headers is None
                                  else italic_headers)
        self.doc = Document()
        section = self.doc.sections[0]
        section.page_width = Cm(21.59)
        section.page_height = Cm(27.94)
        section.left_margin = Cm(2.54)
        section.right_margin = Cm(2.54)
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)

    def set_orientation(self, landscape=True):
        """
        Switch page orientation to accomodate wide/narrow tables/charts.
        """
        body = self.doc.element.body
        has_content = any(not el.tag.endswith('}sectPr') for el in body)
        section = (self.doc.add_section(WD_SECTION.NEW_PAGE) if has_content
                   else self.doc.sections[-1])
        w, h = section.page_width, section.page_height
        if landscape != (w > h):
            section.page_width, section.page_height = h, w
        section.orientation = WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT

    def _text_width_cm(self):
        """Width between the margins on the current page layout."""
        section = self.doc.sections[-1]
        return Emu(section.page_width - section.left_margin
                   - section.right_margin).cm

    def _after_table(self):
        """True if the last thing in the document is a table."""
        content = [el for el in self.doc.element.body if not el.tag.endswith('}sectPr')]
        return bool(content) and content[-1].tag.endswith('}tbl')

    def save(self, output_file: str):
        tmp_path = output_file + ".tmp"
        self.doc.save(tmp_path)
        os.replace(tmp_path, output_file)
        print(f'Table saved to {output_file}')

    # XML helpers
    def _set_cell_border(self, cell, **kwargs):
        self._set_tc_border(cell._tc, **kwargs)

    def _set_tc_border(self, tc, **kwargs):
        tcPr = tc.get_or_add_tcPr()
        tcBorders = tcPr.find(qn('w:tcBorders'))
        if tcBorders is None:
            tcBorders = OxmlElement('w:tcBorders')
            tcPr.append(tcBorders)

        for edge in ('top', 'bottom', 'left', 'right', 'insideH', 'insideV'):
            if edge in kwargs:
                tag = f'w:{edge}'
                element = tcBorders.find(qn(tag))
                if element is None:
                    element = OxmlElement(tag)
                    tcBorders.append(element)
                for key, val in kwargs[edge].items():
                    element.set(qn(f'w:{key}'), str(val))

    def _strip_all_borders(self, table):
        nil = {"val": "nil"}
        for row in table.rows:
            for cell in row.cells:
                self._set_cell_border(cell, top=nil, bottom=nil, left=nil,
                                       right=nil, insideH=nil, insideV=nil)

    def _set_cell_margins(self, cell, top=None, bottom=None, left=None, right=None):
        self._set_tc_margins(cell._tc, top, bottom, left, right)

    def _set_tc_margins(self, tc, top=None, bottom=None, left=None, right=None):
        tcPr = tc.get_or_add_tcPr()
        tcMar = tcPr.find(qn('w:tcMar'))
        if tcMar is None:
            tcMar = OxmlElement('w:tcMar')
            tcPr.append(tcMar)
        for edge, value in (('top', top), ('bottom', bottom),
                            ('left', left), ('right', right)):
            if value is None:
                continue
            tag = f'w:{edge}'
            node = tcMar.find(qn(tag))
            if node is None:
                node = OxmlElement(tag)
                tcMar.append(node)
            node.set(qn('w:w'), str(int(value)))
            node.set(qn('w:type'), 'dxa')

    def _set_fixed_layout(self, table):
        tblPr = table._tbl.tblPr
        layout = tblPr.find(qn('w:tblLayout'))
        if layout is None:
            layout = OxmlElement('w:tblLayout')
            tblPr.append(layout)
        layout.set(qn('w:type'), 'fixed')

    def _set_table_width(self, table, total_cm):
        tblPr = table._tbl.tblPr
        tblW = tblPr.find(qn('w:tblW'))
        if tblW is None:
            tblW = OxmlElement('w:tblW')
            tblPr.append(tblW)
        tblW.set(qn('w:w'), str(int(total_cm * 567)))
        tblW.set(qn('w:type'), 'dxa')

    def _repeat_header_row(self, row):
        trPr = row._tr.get_or_add_trPr()
        tblHeader = OxmlElement('w:tblHeader')
        tblHeader.set(qn('w:val'), "true")
        trPr.append(tblHeader)

    @staticmethod
    def _plain(text):
        """Text without the *italic* markers, for measuring."""
        return re.sub(r"\*([^*\n]+)\*", r"\1", str(text))

    def _set_font(self, cell, text, bold=False, italic=False, size=11,
                  font_name="Calibri", align=WD_ALIGN_PARAGRAPH.LEFT, markup=False):
        """Write `text` into cell. "\n" starts a new line; with markup=True, *text* between asterisks is set in italics."""
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = align

        def add_run(run_text, run_italic):
            run = p.add_run(run_text)
            run.bold = bold
            run.italic = run_italic
            run.font.size = Pt(size)
            run.font.name = font_name
            rPr = run._element.get_or_add_rPr()
            rFonts = rPr.find(qn('w:rFonts'))
            if rFonts is None:
                rFonts = OxmlElement('w:rFonts')
                rPr.append(rFonts)
            rFonts.set(qn('w:ascii'), font_name)
            rFonts.set(qn('w:hAnsi'), font_name)
            return run

        lines = str(text).split("\n")
        for n, line in enumerate(lines):
            pieces = re.split(r"\*([^*]+)\*", line) if markup else [line]
            run = None
            for j, piece in enumerate(pieces):
                if piece or len(pieces) == 1:
                    run = add_run(piece, italic or (markup and j % 2 == 1))
            if n < len(lines) - 1:
                (run or add_run("", italic)).add_break()

    # Column width
    _CALIBRI_EM = {
        " ": .2261, "!": .3257, '"': .4009, "#": .498, "$": .5068, "%": .7148,
        "&": .6821, "'": .2207, "(": .3032, ")": .3032, "*": .498, "+": .498,
        ",": .2495, "-": .3062, ".": .2524, "/": .3862, "0": .5068, "1": .5068,
        "2": .5068, "3": .5068, "4": .5068, "5": .5068, "6": .5068, "7": .5068,
        "8": .5068, "9": .5068, ":": .2676, ";": .2676, "<": .498, "=": .498,
        ">": .498, "?": .4634, "@": .894, "A": .5786, "B": .5439, "C": .5332,
        "D": .6152, "E": .4883, "F": .4595, "G": .6309, "H": .623, "I": .252,
        "J": .3188, "K": .5195, "L": .4204, "M": .855, "N": .6455, "O": .6621,
        "P": .5166, "Q": .6729, "R": .543, "S": .4595, "T": .4873, "U": .6416,
        "V": .5674, "W": .8896, "X": .519, "Y": .4873, "Z": .4683, "[": .3066,
        "\\": .3862, "]": .3066, "^": .498, "_": .498, "`": .291, "a": .479,
        "b": .5254, "c": .4229, "d": .5254, "e": .4976, "f": .3052, "g": .4707,
        "h": .5254, "i": .2295, "j": .2393, "k": .4546, "l": .2295, "m": .7988,
        "n": .5254, "o": .5273, "p": .5254, "q": .5254, "r": .3486, "s": .3911,
        "t": .335, "u": .5254, "v": .4517, "w": .7148, "x": .4331, "y": .4526,
        "z": .395, "{": .3145, "|": .4604, "}": .3145, "~": .498,
    }
    _TIMES_EM = {
        " ": .25, "!": .333, '"': .4082, "#": .5, "$": .5, "%": .833,
        "&": .7778, "'": .1802, "(": .333, ")": .333, "*": .5, "+": .564,
        ",": .25, "-": .333, ".": .25, "/": .2778, "0": .5, "1": .5, "2": .5,
        "3": .5, "4": .5, "5": .5, "6": .5, "7": .5, "8": .5, "9": .5,
        ":": .2778, ";": .2778, "<": .564, "=": .564, ">": .564, "?": .4438,
        "@": .9209, "A": .7222, "B": .667, "C": .667, "D": .7222, "E": .6108,
        "F": .5562, "G": .7222, "H": .7222, "I": .333, "J": .3892, "K": .7222,
        "L": .6108, "M": .8892, "N": .7222, "O": .7222, "P": .5562, "Q": .7222,
        "R": .667, "S": .5562, "T": .6108, "U": .7222, "V": .7222, "W": .9438,
        "X": .7222, "Y": .7222, "Z": .6108, "[": .333, "\\": .2778, "]": .333,
        "^": .4692, "_": .5, "`": .333, "a": .4438, "b": .5, "c": .4438,
        "d": .5, "e": .4438, "f": .333, "g": .5, "h": .5, "i": .2778,
        "j": .2778, "k": .5, "l": .2778, "m": .7778, "n": .5, "o": .5,
        "p": .5, "q": .5, "r": .333, "s": .3892, "t": .2778, "u": .5,
        "v": .5, "w": .7222, "x": .5, "y": .5, "z": .4438, "{": .48,
        "|": .2002, "}": .48, "~": .541,
    }
    _ARIAL_EM = {
        " ": .2778, "!": .2778, '"': .355, "#": .5562, "$": .5562, "%": .8892,
        "&": .667, "'": .1909, "(": .333, ")": .333, "*": .3892, "+": .584,
        ",": .2778, "-": .333, ".": .2778, "/": .2778, "0": .5562, "1": .5562,
        "2": .5562, "3": .5562, "4": .5562, "5": .5562, "6": .5562, "7": .5562,
        "8": .5562, "9": .5562, ":": .2778, ";": .2778, "<": .584, "=": .584,
        ">": .584, "?": .5562, "@": 1.0151, "A": .667, "B": .667, "C": .7222,
        "D": .7222, "E": .667, "F": .6108, "G": .7778, "H": .7222, "I": .2778,
        "J": .5, "K": .667, "L": .5562, "M": .833, "N": .7222, "O": .7778,
        "P": .667, "Q": .7778, "R": .7222, "S": .667, "T": .6108, "U": .7222,
        "V": .667, "W": .9438, "X": .667, "Y": .667, "Z": .6108, "[": .2778,
        "\\": .2778, "]": .2778, "^": .4692, "_": .5562, "`": .333, "a": .5562,
        "b": .5562, "c": .5, "d": .5562, "e": .5562, "f": .2778, "g": .5562,
        "h": .5562, "i": .2222, "j": .2222, "k": .5, "l": .2222, "m": .833,
        "n": .5562, "o": .5562, "p": .5562, "q": .5562, "r": .333, "s": .5,
        "t": .2778, "u": .5562, "v": .5, "w": .7222, "x": .5, "y": .5,
        "z": .5, "{": .334, "|": .2598, "}": .334, "~": .584,
    }

    @classmethod
    def _metrics_for(cls, font_name):
        name = (font_name or "").lower()
        if "times" in name or "serif" in name or "georgia" in name:
            return cls._TIMES_EM
        if "arial" in name or "helvetica" in name:
            return cls._ARIAL_EM
        return cls._CALIBRI_EM

    @classmethod
    def _text_cm(cls, text, font_size, metrics, bold=False):
        fallback = 0.5
        em = max(sum(metrics.get(" " if ch == "\u00a0" else ch, fallback) for ch in line)
                 for line in str(text).split("\n"))
        if bold:
            em *= 1.03
        return em * font_size * 0.03528

    @classmethod
    def _widest_token_cm(cls, text, font_size, metrics, bold=False):
        widest = 0.0
        for word in str(text).replace("\n", " ").split(" "):
            for piece in word.replace('-', '- ').split(" "):
                widest = max(widest, cls._text_cm(piece, font_size, metrics, bold))
        return widest

    def _compute_col_widths(self, display_df, font_size, damping,
                             min_col_cm, cell_pad_cm, font_name="Calibri",
                             bold_headers=False, available_cm=None):
        if available_cm is None:
            available_cm = self._text_width_cm()
        metrics = self._metrics_for(font_name)

        mins, weights, fulls = [], [], []
        for i, col in enumerate(display_df.columns):
            values = [str(v) for v in display_df.iloc[:, i].tolist()]

            floor_cm = self._widest_token_cm(col, font_size, metrics, bold_headers)
            for v in values:
                floor_cm = max(floor_cm,
                               self._widest_token_cm(v, font_size, metrics))

            min_cm = max(floor_cm + cell_pad_cm, min_col_cm)
            mins.append(min_cm)

            desired_cm = max(
                [self._text_cm(col, font_size, metrics, bold_headers), floor_cm]
                + [self._text_cm(v, font_size, metrics) for v in values]
            )
            weights.append(desired_cm ** damping)
            fulls.append(max(desired_cm + cell_pad_cm, min_cm))

        total_min = sum(mins)
        if total_min >= available_cm:
            scale = available_cm / total_min
            return [m * scale for m in mins]

        widths = list(mins)
        leftover = available_cm - total_min
        for i in sorted(range(len(widths)), key=lambda i: fulls[i] - mins[i]):
            need = fulls[i] - widths[i]
            if 0 < need <= leftover:
                widths[i] += need
                leftover -= need
        weight_sum = sum(weights)
        return [w_ + leftover * (w / weight_sum)
                for w_, w in zip(widths, weights)]

    def add_table(self, df, table_number=None, title=None, notes=None,
                  font_name="Times New Roman", font_size=10,
                  decimals=2, col_widths_cm=None,
                  bold_headers=False, numeric_align="center",
                  caption_line_spacing=1.15, caption_space_pt=6,
                  title_gap_pt=8, note_gap_pt=3,
                  header_pad_pt=5, auto_width=True,
                  width_damping=0.5, min_col_cm=1.2, cell_pad_cm=0.45,
                  labels=None, group_col=None, group_n_col=None,
                  group_align="center", group_gap_pt=5, spanner_gap_cm=0.2):
        """
        Append an APA 7-style formatted table to `self.doc` for DataFrame `df`.
        """
        lbl = {**self.labels, **(labels or {})}
        def _caption_paragraph(text, bold=False, italic=False, space_after=None):
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pf = p.paragraph_format
            pf.line_spacing = caption_line_spacing
            pf.space_before = Pt(0)
            pf.space_after = Pt(caption_space_pt if space_after is None
                                else space_after)
            run = p.add_run(text)
            run.bold = bold
            run.italic = italic
            run.font.name = font_name
            run.font.size = Pt(font_size)
            return p

        after_table = self._after_table()
        first_caption = None
        if table_number is not None:
            first_caption = _caption_paragraph(f"Table {table_number}", bold=True)
        if title:
            p = _caption_paragraph(title, italic=True, space_after=title_gap_pt)
            first_caption = first_caption or p
        if after_table and first_caption is not None:
            first_caption.paragraph_format.space_before = Pt(12)

        # Headers: a plain name, or a (spanner, sub-heading) tuple
        def _split_head(col):
            if isinstance(col, tuple):
                parts = [p for p in col if str(p) != ""]
                if len(parts) == 1:
                    return None, parts[0]
                if len(parts) == 2:
                    return parts[0], parts[1]
                raise ValueError(f"column {col!r}: use (spanner, sub-heading)")
            return None, col
        heads = [_split_head(c) for c in df.columns]
        position = {sub: i for i, (top, sub) in enumerate(heads) if top is None}
        
        work = df.copy()
        work.columns = range(work.shape[1])

        # Consistent decimals for numeric columns. Labels for text cells
        numeric_pos, cells = set(), {}
        for i in range(work.shape[1]):
            series = work[i]
            if (pd.api.types.is_numeric_dtype(series)
                    and not pd.api.types.is_bool_dtype(series)):
                numeric_pos.add(i)
                if pd.api.types.is_integer_dtype(series):
                    as_int = True
                else:
                    non_null = series.dropna()
                    as_int = len(non_null) > 0 and (non_null == non_null.round(0)).all()
                fmt = "{:,.0f}" if as_int else "{:,.%df}" % decimals
                cells[i] = [fmt.format(x) if pd.notnull(x) else "" for x in series]
            else:
                cells[i] = ["" if (not isinstance(v, str) and pd.isnull(v))
                            else str(lbl.get(v, v)) if isinstance(v, str) else str(v)
                            for v in series]
        heads = [(None if top is None else lbl.get(top, top), lbl.get(sub, sub))
                 for top, sub in heads]

        # Group heading rows
        hidden, group_of_row = set(), None
        if group_col is not None:
            gi = position[group_col]
            hidden.add(gi)
            suffix = {}
            if group_n_col is not None:
                ni = position[group_n_col]
                per_group = {}
                for g, n in zip(cells[gi], work[ni]):
                    if pd.notnull(n):
                        per_group.setdefault(g, set()).add(n)
                if per_group and all(len(v) == 1 for v in per_group.values()):
                    hidden.add(ni)
                    suffix = {g: f" (*n* = {next(iter(v)):,.0f})"
                              for g, v in per_group.items()}
                else:
                    warnings.warn(f"'{group_n_col}' varies within a group; "
                                  "keeping it as a column.")
            group_of_row = [g + suffix.get(g, "") for g in cells[gi]]

        # Column layout
        layout = []
        for i in range(work.shape[1]):
            if i in hidden:
                continue
            if layout and layout[-1] is not None:
                prev_top, top = heads[layout[-1]][0], heads[i][0]
                if prev_top is not None and top is not None and prev_top != top:
                    layout.append(None)
            layout.append(i)
        data_cols = [i for i in layout if i is not None]
        gap_cols = [c for c, i in enumerate(layout) if i is None]
        has_spanner = any(heads[i][0] is not None for i in data_cols)
        n_head = 2 if has_spanner else 1

        # Body rows
        body = []
        for r in range(len(work)):
            if group_of_row is not None and (r == 0 or group_of_row[r] != group_of_row[r - 1]):
                body.append(("group", group_of_row[r]))
            body.append(("row", r))

        table = self.doc.add_table(rows=n_head + len(body), cols=len(layout))
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.style = "Table Grid"
        self._strip_all_borders(table)

        # Column widths
        available_cm = self._text_width_cm() - spanner_gap_cm * len(gap_cols)
        data_widths = col_widths_cm
        if data_widths is None and auto_width:
            measure = pd.DataFrame({k: cells[i] for k, i in enumerate(data_cols)})
            measure.columns = pd.Index([self._plain(heads[i][1]) for i in data_cols],
                                       tupleize_cols=False)
            data_widths = self._compute_col_widths(
                measure, font_size, width_damping, min_col_cm,
                cell_pad_cm, font_name, bold_headers, available_cm=available_cm
            )
            # Spanner
            metrics = self._metrics_for(font_name)
            k = 0
            while k < len(data_cols):
                top = heads[data_cols[k]][0]
                k2 = k
                while (top is not None and k2 + 1 < len(data_cols)
                       and heads[data_cols[k2 + 1]][0] == top
                       and layout.index(data_cols[k2 + 1]) == layout.index(data_cols[k2]) + 1):
                    k2 += 1
                if top is not None:
                    need = (self._text_cm(self._plain(top), font_size, metrics, bold_headers)
                            + cell_pad_cm)
                    have = sum(data_widths[k:k2 + 1])
                    if need > have:
                        extra = (need - have) / (k2 - k + 1)
                        for j in range(k, k2 + 1):
                            data_widths[j] += extra
                k = k2 + 1
            total = sum(data_widths)
            if total > available_cm:
                data_widths = [w * available_cm / total for w in data_widths]

        if data_widths:
            it = iter(data_widths)
            widths = [spanner_gap_cm if i is None else next(it) for i in layout]
            table.autofit = False
            self._set_fixed_layout(table)
            self._set_table_width(table, sum(widths))
            for idx, column in enumerate(table.columns):
                column.width = Cm(widths[idx])
            for row in table.rows:
                row_cells = row.cells
                for idx, cell in enumerate(row_cells):
                    cell.width = Cm(widths[idx])
                for idx in gap_cols:
                    self._set_cell_margins(row_cells[idx], left=0, right=0)
        else:
            table.autofit = True

        thick = {"sz": 12, "val": "single", "color": "000000"}
        thin = {"sz": 6, "val": "single", "color": "000000"}

        # Header: sub-headings on the last header row
        sub_cells = table.rows[n_head - 1].cells
        for c, i in enumerate(layout):
            if i is None:
                continue
            text = str(heads[i][1])
            self._set_font(sub_cells[c], text, bold=bold_headers,
                           italic=text in self.italic_headers,
                           size=font_size, font_name=font_name,
                           align=WD_ALIGN_PARAGRAPH.CENTER, markup=True)
            if header_pad_pt:
                self._set_cell_margins(sub_cells[c], bottom=header_pad_pt * 20)

        # Header: spanners on the first row merged across columns
        if has_spanner:
            top_row = table.rows[0]
            c = 0
            while c < len(layout):
                i = layout[c]
                top = None if i is None else heads[i][0]
                if top is None:
                    c += 1
                    continue
                c2 = c
                while (c2 + 1 < len(layout) and layout[c2 + 1] is not None
                       and heads[layout[c2 + 1]][0] == top):
                    c2 += 1
                cell = top_row.cells[c]
                if c2 > c:
                    cell = cell.merge(top_row.cells[c2])
                self._set_font(cell, str(top), bold=bold_headers, size=font_size,
                               font_name=font_name,
                               align=WD_ALIGN_PARAGRAPH.CENTER, markup=True)
                self._set_cell_margins(cell, bottom=40)
                self._set_tc_border(cell._tc, bottom=thin)
                c = c2 + 1
        for h in range(n_head):
            self._repeat_header_row(table.rows[h])

        # Body rows
        group_alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT,
                           "center": WD_ALIGN_PARAGRAPH.CENTER}[group_align]
        for k, (kind, value) in enumerate(body):
            row = table.rows[n_head + k]
            if kind == "group":
                row_cells = row.cells
                cell = (row_cells[0].merge(row_cells[-1]) if len(row_cells) > 1
                        else row_cells[0])
                self._set_font(cell, value, size=font_size, font_name=font_name,
                               align=group_alignment, markup=True)
                if k > 0 and group_gap_pt:
                    self._set_cell_margins(cell, top=group_gap_pt * 20)
            else:
                row_cells = row.cells
                first_data = True
                for c, i in enumerate(layout):
                    if i is None:
                        continue
                    if first_data:
                        align = WD_ALIGN_PARAGRAPH.LEFT
                    elif i in numeric_pos and numeric_align == "right":
                        align = WD_ALIGN_PARAGRAPH.RIGHT
                    else:
                        align = WD_ALIGN_PARAGRAPH.CENTER
                    first_data = False
                    self._set_font(row_cells[c], cells[i][value],
                                   size=font_size, font_name=font_name, align=align)
            if header_pad_pt and k == 0:
                for tc in row._tr.tc_lst:
                    self._set_tc_margins(tc, top=header_pad_pt * 10)

        # Three rule lines
        for tc in table.rows[0]._tr.tc_lst:
            self._set_tc_border(tc, top=thick)
        for tc in table.rows[n_head - 1]._tr.tc_lst:
            self._set_tc_border(tc, bottom=thin)
        for tc in table.rows[-1]._tr.tc_lst:
            self._set_tc_border(tc, bottom=thick)

        # Notes
        if notes:
            note_list = [notes] if isinstance(notes, str) else notes
            for i, note in enumerate(note_list):
                gap = note_gap_pt if i == 0 else None
                p = _caption_paragraph(note, italic=True)
                if gap is not None:
                    p.paragraph_format.space_before = Pt(gap)

        return table

    def add_figure(self, figure, figure_number=None, title=None, notes=None,
                   width_cm=None, font_name="Times New Roman", font_size=10, dpi=300,
                   caption_line_spacing=1.15, caption_space_pt=6,
                   title_gap_pt=8, note_gap_pt=3, close=True):
        """Append an APA 7-style figure."""
        text_width_cm = self._text_width_cm()

        if hasattr(figure, "savefig"):
            buf = io.BytesIO()
            figure.savefig(buf, format="png", dpi=dpi)
            buf.seek(0)
            image = buf
            if width_cm is None:
                width_cm = figure.get_figwidth() * 2.54
            if close:
                import matplotlib.pyplot as plt
                plt.close(figure)
        else:
            image = figure
            if width_cm is None:
                width_cm = text_width_cm
        width_cm = min(width_cm, text_width_cm)

        def _caption(text, bold=False, italic=False, space_after=None):
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pf = p.paragraph_format
            pf.line_spacing = caption_line_spacing
            pf.space_before = Pt(0)
            pf.space_after = Pt(caption_space_pt if space_after is None
                                else space_after)
            pf.keep_with_next = True
            run = p.add_run(text)
            run.bold = bold
            run.italic = italic
            run.font.name = font_name
            run.font.size = Pt(font_size)
            return p

        after_table = self._after_table()
        first_caption = None
        if figure_number is not None:
            first_caption = _caption(f"Figure {figure_number}", bold=True)
        if title:
            p = _caption(title, italic=True, space_after=title_gap_pt)
            first_caption = first_caption or p
        if after_table and first_caption is not None:
            first_caption.paragraph_format.space_before = Pt(12)

        pic = self.doc.add_paragraph()
        pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pic.paragraph_format.space_after = Pt(0)
        pic.paragraph_format.keep_with_next = bool(notes)
        pic.add_run().add_picture(image, width=Cm(width_cm))

        if notes:
            note_list = [notes] if isinstance(notes, str) else notes
            for i, note in enumerate(note_list):
                p = self.doc.add_paragraph()
                pf = p.paragraph_format
                pf.line_spacing = caption_line_spacing
                pf.space_before = Pt(note_gap_pt if i == 0 else 0)
                pf.space_after = Pt(caption_space_pt)
                lead, rest = "", note
                for prefix in ("Note.", "Note:"):
                    if note.startswith(prefix):
                        lead, rest = "Note.", note[len(prefix):]
                        break
                for text, italic in ((lead, True), (rest, False)):
                    if text:
                        run = p.add_run(text)
                        run.italic = italic
                        run.font.name = font_name
                        run.font.size = Pt(font_size)