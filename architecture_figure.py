"""Vector schematic for the clean deterministic method (not empirical data)."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np


def draw(output, preview=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    if preview is not None:
        preview.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"STIXGeneral","mathtext.fontset":"stix",
                         "pdf.fonttype":42,"font.size":10})
    fig, ax = plt.subplots(figsize=(9.2,4.3))
    ax.set(xlim=(0,16),ylim=(0,7.2))
    ax.axis("off")
    fig.subplots_adjust(left=.02,right=.98,top=.98,bottom=.02)
    ink = "#333b46"
    colors = ("#36769a","#508b6d","#b8704e")
    bands = ("#e3eff7","#e5f0e9","#f6e8df")

    def text(x, y, s, size=10, *, align="center", bold=False):
        ax.text(x,y,s,va="center",ha=align,color="black",fontsize=size,
                weight="bold" if bold else "normal",zorder=8)

    def box(x, y, w, h, s=None, fc="#edf1f6"):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.012,rounding_size=.07",
                                    linewidth=.65,edgecolor=ink,facecolor=fc))
        if s:
            text(x+w/2,y+h/2,s)

    def link(x, y, x2, y2, color=ink):
        ax.add_patch(FancyArrowPatch((x,y),(x2,y2),arrowstyle="-|>",mutation_scale=10,
                                     color=color,lw=.85,shrinkA=0,shrinkB=0))

    def waves(x, y, w, h, color, kind):
        t = np.linspace(0,1,140)
        values = [np.sin(2*np.pi*(1.5*t+.08)), np.cos(2*np.pi*t)*.8+.25*t,
                  .65*np.sin(11*np.pi*t)*np.exp(-((t-.65)/.35)**2)]
        ax.plot(x+w*t,y+.5*h*values[kind],color=color,linewidth=1.25,clip_on=False)

    text(.18,6.85,"(a)  Encode and separate the observed prefix",13,align="left",bold=True)
    box(.22,5.10,2.7,1.28,fc="#f7f9fc")
    for i, color in enumerate(colors):
        waves(.48,5.38+.34*i,2.17,.28,color,i)
    text(1.57,4.86,"Observed variables",9)
    link(2.92,5.75,3.41,5.75)
    box(3.41,5.24,2.8,1.02,"Prefix normalization\nand causal encoder")
    link(6.21,5.75,6.80,5.75)
    box(6.80,5.24,2.77,1.02,"Centered depthwise\nfilters with learned gains")
    link(9.57,5.75,10.14,5.75)
    for i, (y,color,band) in enumerate(zip((6.17,5.75,5.33),colors,bands)):
        box(10.14,y-.16,3.15,.32,fc=band)
        waves(10.30,y,2.18,.25,color,i)
        text(12.86,y,rf"$Z_{{{i+1}}}$",10.5)
    text(14.64,5.74,"Illustrative\ncoordinates",10)

    ax.plot([.17,15.83],[4.50,4.50],color="#b8c5d0",lw=.8)
    text(.18,4.10,"(b)  Continue each coordinate and combine forecasts",13,align="left",bold=True)
    ys = (3.02,2.35,1.68)
    text(1.21,3.60,"Patch fields",10, bold=True)
    text(4.21,3.60,"Shared local blocks",10,bold=True)
    text(7.26,3.60,"Decoded futures",10,bold=True)
    for i, (y,color,band) in enumerate(zip(ys,colors,bands)):
        for jj in range(4):
            for kk in range(2):
                ax.add_patch(Rectangle((.34+.38*jj,y-.22+.24*kk),.30,.19,
                                       facecolor=band,edgecolor=color,linewidth=.62))
        link(1.86,y,2.61,y,color)
        box(2.61,y-.24,3.2,.48,"Local AVP + FiLM",band)
        link(5.81,y,6.36,y,color)
        waves(6.41,y,1.69,.42,color,i)
        link(8.13,y,9.19,2.39,color)
    text(9.90,3.60,"Late aggregation",10,bold=True)
    text(9.90,3.30,"Energy + horizon",8.7)
    box(9.19,2.02,1.43,.73,"Weighted\nsum")
    link(10.62,2.39,11.17,2.39)
    box(11.17,2.02,1.77,.73,"Continuation")
    box(10.36,.99,2.58,.58,"Direct + linear bank")
    link(12.15,1.57,12.15,2.02)
    link(12.94,2.39,13.45,2.39)
    box(13.45,1.98,2.34,.82,"Mixture or reference")
    box(13.45,.99,2.34,.58,"Frozen AVP")
    link(14.62,1.57,14.62,1.98)
    text(14.62,3.14,"Validation chooses path",9.5)
    text(.24,.60,"Color marks coordinate identity. Patches and curves are schematic, not inferred physical processes.",
         8.6,align="left")
    fig.savefig(output,bbox_inches="tight",pad_inches=.06)
    if preview:
        fig.savefig(preview,bbox_inches="tight",pad_inches=.06,dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/figures/latentflow.pdf"))
    parser.add_argument("--preview",type=Path)
    args = parser.parse_args()
    draw(args.output, args.preview)
