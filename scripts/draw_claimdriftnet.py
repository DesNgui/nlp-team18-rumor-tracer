"""Draw the architecture used by the seven-family V7 ensemble."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig,ax=plt.subplots(figsize=(12,6.6))
fig.subplots_adjust(left=.01,right=.99,bottom=.015,top=.985)
ax.set(xlim=(0,12),ylim=(0,6.6))
ax.axis("off")
ink="#16344a"
def box(x,y,w,h,title,body,fill):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.035,rounding_size=0.12",facecolor=fill,edgecolor="#78909b",linewidth=1))
    ax.text(x+w/2,y+h*.67,title,ha="center",va="center",size=13,weight="bold",color=ink)
    ax.text(x+w/2,y+h*.30,body,ha="center",va="center",size=10.3,color=ink,linespacing=1.4)
def arrow(a,b):
    ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="-|>",color="#426273",lw=1.35))
box(2.2,5.3,7.6,.94,"One retelling, two references","Current message  •  Previous message  •  Original story","#e0eef8")
box(.15,3.96,5.55,.95,"Qwen extracts claims","Cached factual clauses with source-text spans","#def2e9")
box(6.25,3.96,5.55,.95,"Sentence and message inputs","Use the retelling and its references directly","#e8eff8")
arrow((4,5.29),(3,4.95));arrow((8,5.29),(9,4.95))
box(.15,2.40,5.55,1.16,"Four claim-based model families","AlignScore on claims  •  V4 text-feature trees\nScore histograms  •  Learned claim attention","#def2e9")
box(6.25,2.40,5.55,1.16,"Three other model families","AlignScore on sentences  •  Frozen DeBERTa NLI\nFine-tuned whole-message DeBERTa","#e8eff8")
arrow((2.93,3.92),(2.93,3.6));arrow((9.02,3.92),(9.02,3.6))
box(2.2,1.13,7.6,.89,"Average the seven families’ ranks","Each family ranks four warning scores against development examples","#fff1d6")
arrow((2.93,2.36),(4.4,2.06));arrow((9,2.36),(7.6,2.06))
box(.25,.03,5.45,.75,"Four warning decisions","Contradiction and addition, each against both references","#e8eef0")
box(6.25,.03,5.45,.75,"Review queue","Highest warning rank first, up to the review budget","#e8eef0")
arrow((4.4,1.09),(3,.81));arrow((7.6,1.09),(9,.81))
fig.savefig(Path(__file__).resolve().parents[1]/"report/figures/claimdriftnet-architecture.png",dpi=180,facecolor="white")
