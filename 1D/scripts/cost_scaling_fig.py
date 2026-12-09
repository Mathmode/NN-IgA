"""Figure of Section 5.7: cost per operation versus free DOFs (output of cost_scaling_1d.py).

Writes one standalone pgfplots file per degree (cost_scaling_p<p>.tex) in --out-dir, with the
data embedded, in the style of the convergence figures; compile each with pdflatex.

Usage:
    python 1D/scripts/cost_scaling_fig.py --csv data_results_v2/icelake/cost_scaling/cost_scaling_1d_p2.csv \
        data_results_v2/icelake/cost_scaling/cost_scaling_1d_p3.csv --out-dir figures/cost_scaling
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HEAD = r"""\documentclass[11pt,tikz,border=2pt]{standalone}
\usepackage{pgfplots}
\usepackage{amsmath}
\pgfplotsset{compat=1.18}
\pgfplotsset{
  table/col sep=comma,
  every axis/.append style={tick label style={font=\footnotesize}, label style={font=\footnotesize},
    legend style={font=\tiny,draw=none,fill=white,fill opacity=0.8,text opacity=1,cells={anchor=west},
      inner sep=2pt,row sep=-1pt,nodes={scale=0.9,transform shape}}, line width=0.9pt, grid=none},
  /series/.is family,
  /series/online/.style={blue,mark=square,solid,line width=1.1pt,mark size=2.2pt},
  /series/alg1/.style={orange!90!black,mark=o,solid,line width=1.1pt,mark size=2.6pt},
  /series/train/.style={green!50!black,mark=triangle,solid,line width=1.1pt,mark size=2.6pt}
}
"""

BODY = r"""\begin{{filecontents*}}[overwrite]{{{name}.csv}}
{csv}\end{{filecontents*}}
\begin{{document}}
\begin{{tikzpicture}}
\begin{{axis}}[width=0.65\textwidth,height=0.5\textwidth,xlabel={{free DOFs $n$}},ylabel={{time (s)}},
  xmode=log,ymode=log,log basis x=10,xmin={xmin},xmax={xmax},ymin={ymin},ymax={ymax},legend pos=north west]
\addplot[/series/train] table[x=n,y=train_per_sample_s]{{{name}.csv}};
\addlegendentry{{training step, per sample}}
\addplot[/series/alg1] table[x=n,y=alg1_iter_s]{{{name}.csv}};
\addlegendentry{{Algorithm~1, one iteration}}
\addplot[/series/online] table[x=n,y=online_s]{{{name}.csv}};
\addlegendentry{{online prediction}}
\addplot[gray,dashed,line width=1.0pt,domain={d0}:{d1},samples=2]{{{c2:.6e}*x^2}};
\addlegendentry{{$\mathcal{{O}}(n^{{2}})$}}
\end{{axis}}
\end{{tikzpicture}}
\end{{document}}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--out-dir", default="figures/cost_scaling")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_csv(f) for f in a.csv], ignore_index=True)
    cols = ["n", "online_s", "alg1_iter_s", "train_per_sample_s"]
    y = df[cols[1:]].to_numpy(dtype=float)
    ymin = 10 ** np.floor(np.log10(np.nanmin(y)))
    ymax = 10 ** np.ceil(np.log10(np.nanmax(y)) + 0.3)
    xmin, xmax = 2.0, 10 ** np.ceil(np.log10(df.n.max()))
    for p, g in df.groupby("p"):
        g = g.sort_values("n")
        name = f"cost_scaling_p{int(p)}"
        big = g[g.n >= g.n.max() / 8]
        c2 = float(np.median(big.online_s / big.n.astype(float) ** 2))
        d1 = float(g.n.max()) * 1.3
        d0 = max(d1 / 40.0, xmin)
        csv = g[cols].to_csv(index=False, float_format="%.6e")
        (out / f"{name}.tex").write_text(HEAD + BODY.format(name=name, csv=csv, xmin=xmin, xmax=xmax, ymin=ymin,
                                                            ymax=ymax, d0=d0, d1=d1, c2=c2 * 0.35))
        print(out / f"{name}.tex")


if __name__ == "__main__":
    main()
