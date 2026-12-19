#!/usr/bin/env python3
"""Synchronizes `paper/main.tex`, `paper/appendix_proofs.tex`, and `paper/references.bib`
directly from the verified `arxiv_paper/sections/` and `arxiv_paper/refs.bib` sources so
every formula, theorem, table, figure, and proof in both builds matches identically.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARXIV = ROOT / "arxiv_paper"
SECS = ARXIV / "sections"
PAPER = ROOT / "paper"


def extract_block(text: str, pattern: str) -> tuple[str, str]:
    m = re.search(pattern, text, flags=re.DOTALL)
    if not m:
        raise RuntimeError(f"Pattern not found: {pattern[:60]}")
    block = m.group(0)
    rest = text[: m.start()] + text[m.end() :]
    return block, rest


def main() -> None:
    # 1. Sync bibliography and all PDF figures
    shutil.copy2(ARXIV / "refs.bib", PAPER / "references.bib")
    (PAPER / "figures").mkdir(parents=True, exist_ok=True)
    for pdf in sorted((ARXIV / "figures").glob("*.pdf")):
        dst = PAPER / "figures" / pdf.name
        if pdf.resolve() != dst.resolve():
            shutil.copy2(pdf, dst)

    # 2. Read verified main sections; move secondary supplementary floats
    # (`fig:tier1`, `tab:collinear_verify`, `fig:foundation_8b_32b`) to Appendix E
    # in the compact conference build while preserving every label and cross-reference!
    s0 = (SECS / "0_abstract.tex").read_text()
    s1 = (SECS / "1_introduction.tex").read_text()
    fig1_conf = r"""\begin{figure}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/fig_whiteboard_sketchnote.pdf}
  \caption{\textbf{Moving a value without rewriting it.} A bisector projection sends $(1,0)$ to $(1/2,1/2)$, leaving one quarter of the initial squared signal at $B$. The bars show the sharp bound on local orthonormal chains. A quarter-turn reaches $(0,1)$ and also sends $B$ to $-A$. The middle plot shows transverse sensitivity to the previous unit key for $d_k\ge3$. At right, chunk $c$ reads $S_{[c]}$ and emits $S_{[c+1]}$. Pass~C shows the WY readout with $\Lambda_c=\operatorname{Diag}(e^{\psi_c})$. Schur uses equivalent regrouped coefficients. Single-token decode bypasses the chunk passes. The state comparison assumes equal precision.}
  \label{fig:architecture}
  \label{fig:overview}
\end{figure}
"""
    if r"\label{fig:overview}" not in s1:
        s1 = s1.replace(r"\paragraph{One value admits a shortcut.}", fig1_conf + "\n" + r"\paragraph{One value admits a shortcut.}", 1)
    s2 = (SECS / "2_pathology.tex").read_text()
    s3 = (SECS / "3_method.tex").read_text()
    s4 = (SECS / "4_experiments.tex").read_text()
    s5 = (SECS / "5_boundaries.tex").read_text()
    s6 = (SECS / "6_conclusion.tex").read_text()

    fig_tier1, s4 = extract_block(
        s4, r"\\begin\{figure\}\[!htbp\]\s*\\centering\s*\\includegraphics\[width=\\textwidth\]\{figures/fig2_tier1_microscopes\.pdf\}.*?\\end\{figure\}\n*"
    )
    tab_collinear, s4 = extract_block(
        s4, r"\\begin\{table\}\[!htbp\]\s*\\centering\s*\\caption\{Dense full-Jacobian SVD verification.*?\\end\{table\}\n*"
    )
    fig_found, s4 = extract_block(
        s4, r"\\begin\{figure\}\[!htbp\]\s*\\centering\s*\\includegraphics\[width=\\textwidth\]\{figures/fig7_foundation_8b_32b\.pdf\}.*?\\end\{figure\}\n*"
    )

    # Tighten float specifiers slightly for compact 10pt conference layout
    def compact_floats(t: str) -> str:
        return t.replace("[!htbp]", "[t]")

    header = r"""\documentclass[10pt,letterpaper]{article}

\usepackage[top=0.88in,bottom=0.88in,left=0.90in,right=0.90in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{amsmath,amssymb,amsthm,mathtools}
\usepackage{bm}
\usepackage{url}
\usepackage{placeins}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{array}
\usepackage{enumitem}
\usepackage{algorithm}
\usepackage{algpseudocode}
\usepackage{graphicx}
\usepackage[table]{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc,fit,backgrounds}
\usepackage[most]{tcolorbox}
\usepackage[numbers,sort&compress]{natbib}
\usepackage[unicode=true,colorlinks=true,linkcolor=blue!55!black,citecolor=blue!55!black,urlcolor=blue!55!black]{hyperref}
\pdfstringdefDisableCommands{%
  \def\texttt#1{#1}%
  \def\emph#1{#1}%
  \def\textbf#1{#1}%
  \def\bm#1{#1}%
}

\definecolor{ImpInk}{HTML}{181E25}
\definecolor{ImpDisplay}{HTML}{0F172A}
\definecolor{ImpMuted}{HTML}{475569}
\definecolor{ImpRule}{HTML}{CBD5E1}
\definecolor{ImpCoverBg}{HTML}{F8FAFC}
\definecolor{ImpPetrol}{HTML}{0F4C5C}
\definecolor{ImpTeal}{HTML}{115E59}
\definecolor{ImpIndigo}{HTML}{3730A3}
\definecolor{ImpAmber}{HTML}{92400E}
\definecolor{ImpRose}{HTML}{9F1239}
\definecolor{ImpThmBg}{HTML}{F0F7FA}
\definecolor{ImpLemBg}{HTML}{F0FDFA}
\definecolor{ImpDefBg}{HTML}{EEF2FF}
\definecolor{ImpRemBg}{HTML}{FFFBEB}
\definecolor{ImpProbBg}{HTML}{FFF1F2}

\newtcolorbox{thmrestatementbox}{
  enhanced, breakable, frame hidden,
  colback=ImpThmBg,
  borderline west={2.2pt}{0pt}{ImpPetrol},
  arc=3pt, left=7pt, right=7pt, top=5pt, bottom=5pt,
  before skip=6pt, after skip=6pt
}

\newtcolorbox{lemrestatementbox}{
  enhanced, breakable, frame hidden,
  colback=ImpLemBg,
  borderline west={2.2pt}{0pt}{ImpTeal},
  arc=3pt, left=7pt, right=7pt, top=5pt, bottom=5pt,
  before skip=6pt, after skip=6pt
}

\newcommand{\R}{\mathbb{R}}
\newcommand{\N}{\mathbb{N}}
\newcommand{\E}{\mathbb{E}}
\newcommand{\Sphere}{\mathbb{S}}
\newcommand{\SO}{\mathrm{SO}}
\newcommand{\Orth}{\mathrm{O}}
\newcommand{\so}{\mathfrak{so}}
\newcommand{\Diag}{\mathrm{Diag}}
\newcommand{\opnorm}[1]{\left\|#1\right\|_{\mathrm{op}}}
\newcommand{\fnorm}[1]{\left\|#1\right\|_{F}}

\theoremstyle{plain}
\newtheorem{theorem}{Theorem}[section]
\newtheorem{proposition}[theorem]{Proposition}
\newtheorem{lemma}[theorem]{Lemma}
\newtheorem{corollary}[theorem]{Corollary}

\theoremstyle{definition}
\newtheorem{definition}{Definition}[section]
\newtheorem{example}[theorem]{Example}
\newtheorem{assumption}[theorem]{Assumption}
\newtheorem{openproblem}{Open Problem}[section]

\theoremstyle{remark}
\newtheorem{remark}[theorem]{Remark}

\setlength{\parskip}{0.22em}
\setlength{\parindent}{0pt}
\setlength{\floatsep}{6pt plus 2pt minus 2pt}
\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}
\setlength{\intextsep}{6pt plus 2pt minus 2pt}
\sloppy

\title{\textbf{Linear Attention Needs State Rotation}}

\author{
  \textbf{Xiaoyu Li}\\[2pt]
  University of New South Wales\\
  \texttt{xiaoyu.li2@unsw.edu.au}
}
\date{}

\begin{document}
\maketitle
\vspace{-1.2em}
"""

    footer = r"""
\label{end-of-main}
\bibliographystyle{unsrtnat}
\bibliography{references}

\clearpage
\appendix
\input{appendix_proofs}

\end{document}
"""

    main_tex = (
        header
        + "\n"
        + s0.strip()
        + "\n\n"
        + compact_floats("\n\n".join([s1.strip(), s2.strip(), s3.strip(), s4.strip(), s5.strip(), s6.strip()]))
        + "\n"
        + footer
    )
    (PAPER / "main.tex").write_text(main_tex)

    # 3. Assemble `paper/appendix_proofs.tex` from A..G + moved supplementary floats + 7_reproducibility
    s7 = (SECS / "7_reproducibility.tex").read_text().strip()
    sA = (SECS / "A_notation.tex").read_text().strip()
    sB = (SECS / "B_proofs.tex").read_text().strip()
    sC = (SECS / "C_additional_theory.tex").read_text().strip()
    sD = (SECS / "D_algorithms.tex").read_text().strip()
    sE = (SECS / "E_results.tex").read_text().strip()
    sF = (SECS / "F_related.tex").read_text().strip()
    sG = (SECS / "G_open_problems.tex").read_text().strip()

    # Append the 3 supplementary floats cleanly into Appendix E
    sE_full = sE + "\n\n" + fig_tier1.strip() + "\n\n" + tab_collinear.strip() + "\n\n" + fig_found.strip()

    appendix_tex = "\n\n".join([s7, sA, sB, sC, sD, sE_full, sF, sG]) + "\n"
    (PAPER / "appendix_proofs.tex").write_text(appendix_tex)
    print("Synchronized paper/main.tex, paper/appendix_proofs.tex, and paper/references.bib!")


if __name__ == "__main__":
    main()
