"""Reproducible visualization of measured KPA results, no smoothing."""
import csv,json,os,re,sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0,os.environ["NATURE_FIGURE_SCRIPTS"])
from audit_panel_alignment import require_matplotlib_panel_alignment
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/"results"; F=ROOT/"figures"
F.mkdir(exist_ok=True)
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
 "pdf.fonttype":42,"svg.fonttype":"none","font.size":7,"axes.spines.right":False,
 "axes.spines.top":False,"axes.linewidth":0.7,"legend.frameon":False})

def loadlines(name):return [json.loads(x) for x in (R/name).read_text(encoding="utf8").splitlines()]
a=loadlines("anchor_metrics.jsonl"); q=loadlines("quantizer_metrics.jsonl")
p=loadlines("perceptual_metrics.jsonl")
def metric_rows():
    rows=[]
    for rec in a+q:
        method=rec["method"]
        match={"candidate_graph":"candidate_graph","opened_postings":"opened_postings",
               "learned_quantizer_public_search":"quantizer","prior":"prior","public_prior":"public_prior"}[method]
        suffix=f"{match}_a{rec['anchors']}_r{rec['replicate']}"+(f"_t{rec['T']}" if rec["T"] else "")
        percept=next(x for x in p if x["file"]==suffix)
        rows.append(dict(**rec,lpips_alex=percept["lpips_alex"],clip_vit_b32_cosine=percept["clip_vit_b32_cosine"]))
    return rows
records=metric_rows()
metrics=("accuracy","cosine","ssim","anchor_recall10","coverage","lpips_alex","clip_vit_b32_cosine")
out=[]
for rho in (.001,.01,.05):
 for method in ("prior","public_prior","candidate_graph","opened_postings","learned_quantizer_public_search"):
  for T in ((0,) if method in ("prior","public_prior") else (100,1000,10000)):
   z=[r for r in records if r["rho"]==rho and r["method"]==method and r["T"]==T]
   assert len(z)==3
   row={"rho":rho,"T":T,"method":method,"anchor_sets":3,"n_unknown":2000,"n_perceptual":128}
   for m in metrics:
    vals=[r[m] for r in z];row.update({m+"_mean":np.mean(vals),m+"_min":min(vals),m+"_max":max(vals)})
   out.append(row)
with (R/"metric_summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)

colors={"candidate_graph":"#176B88","opened_postings":"#D07838","learned_quantizer_public_search":"#785A98"}
styles={"candidate_graph":"o","opened_postings":"s","learned_quantizer_public_search":"^"}
labels={"candidate_graph":"Candidate graph","opened_postings":"Opened postings","learned_quantizer_public_search":"Learned quantizer"}
Ts=np.array([100,1000,10000])
if np.any(Ts <= 0):
    raise ValueError("The query counts must be positive on a logarithmic axis")

def series(ax,rho,metric):
    for method in colors:
        vals=[];lo=[];hi=[]
        for T in Ts:
            z=[r[metric] for r in records if r["rho"]==rho and r["T"]==T and r["method"]==method]
            assert len(z)==3
            vals.append(np.mean(z));lo.append(min(z));hi.append(max(z))
        ax.plot(Ts,vals,color=colors[method],marker=styles[method],markersize=3,lw=1.1)
        ax.fill_between(Ts,lo,hi,color=colors[method],alpha=.13,lw=0)
    base=np.mean([r[metric] for r in records if r["rho"]==rho and r["method"]=="prior"])
    ax.axhline(base,color="#6b7075",ls="--",lw=.8)
    public_base=np.mean([r[metric] for r in records if r["rho"]==rho and r["method"]=="public_prior"])
    ax.axhline(public_base,color="#232629",ls=":",lw=.8)
    ax.set_xscale("log");ax.set_xticks(Ts,labels=["100","1k","10k"])
    ax.tick_params(length=2,width=.6,pad=2)
    ax.grid(axis="y",color="#e9ebed",lw=.55)

def panel_label(ax,label):
    ax.text(-0.18,1.08,label,transform=ax.transAxes,fontsize=8,fontweight="bold",va="top",ha="left")

handles=[Line2D([0],[0],color=colors[m],marker=styles[m],lw=1.1,markersize=3,label=labels[m]) for m in colors]
handles.append(Line2D([0],[0],color="#6b7075",ls="--",lw=.8,label="Anchor-only prior"))
handles.append(Line2D([0],[0],color="#232629",ls=":",lw=.8,label="Public-data prior"))

def save(fig,name):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=F/f"{name}.alignment.json",
      overlay_svg=F/f"{name}.alignment.svg",tolerance_pt=1.5,gutter_tolerance_pt=1.5,
      require_panel_labels=True,strict=True)
    fig.savefig(F/f"{name}.pdf");fig.savefig(F/f"{name}.svg");fig.savefig(F/f"{name}.png",dpi=300)
    fig.savefig(F/f"{name}.tiff",dpi=600,pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)

fig,axs=plt.subplots(3,3,figsize=(7.2,5.7))
for i,rho in enumerate((.001,.01,.05)):
 for j,(metric,title,lim) in enumerate((("accuracy","Digit accuracy",(0,1)),("cosine","Embedding cosine",(.5,1)),("ssim","Image SSIM",(0,.8)))):
    ax=axs[i,j];series(ax,rho,metric);ax.set_ylim(*lim);panel_label(ax,"abcdefghi"[i*3+j])
    if i==0:ax.set_title(title,pad=7,fontsize=8)
    if j==0:ax.set_ylabel(f"Known {rho*100:g}%",fontsize=7)
    if i==2:ax.set_xlabel("Queries T")
fig.subplots_adjust(left=.095,right=.985,top=.94,bottom=.18,wspace=.42,hspace=.47)
fig.legend(handles=handles,loc="lower center",ncol=3,bbox_to_anchor=(.5,.012),fontsize=6.7,columnspacing=1)
save(fig,"reconstruction_matrix")

fig,axs=plt.subplots(3,2,figsize=(5.8,5.8))
for i,rho in enumerate((.001,.01,.05)):
 for j,(metric,title,lim) in enumerate((("lpips_alex","LPIPS (lower is better)",(0,.65)),("clip_vit_b32_cosine","CLIP cosine",(.80,1.0)))):
    ax=axs[i,j];series(ax,rho,metric);ax.set_ylim(*lim);panel_label(ax,"abcdef"[i*2+j])
    if i==0:ax.set_title(title,pad=7,fontsize=8)
    if j==0:ax.set_ylabel(f"Known {rho*100:g}%",fontsize=7)
    if i==2:ax.set_xlabel("Queries T")
fig.subplots_adjust(left=.12,right=.98,top=.94,bottom=.18,wspace=.40,hspace=.48)
fig.legend(handles=handles,loc="lower center",ncol=3,bbox_to_anchor=(.5,.01),fontsize=6.5,columnspacing=1)
save(fig,"perceptual_matrix")

# Fixed first 12 held-out targets; grayscale display uses unaltered 8-bit output.
names=["targets","prior_a1000_r1","candidate_graph_a1000_r1_t1000","opened_postings_a1000_r1_t1000","quantizer_a1000_r1_t1000"]
images=[np.load(ROOT/"recon"/(name+".npz"))["images"][:12].reshape(12,28,28) for name in names]
space=4; canvas=np.zeros((5*28+4*space,12*28+11*space),np.uint8)
for r in range(5):
 for c in range(12):canvas[r*(28+space):r*(28+space)+28,c*(28+space):c*(28+space)+28]=images[r][c]
fig,ax=plt.subplots(figsize=(9.2,4));ax.imshow(canvas,cmap="gray",vmin=0,vmax=255,interpolation="nearest")
ax.set_xticks([]);ax.set_yticks([r*(28+space)+13.5 for r in range(5)],labels=["Target","Anchor prior","Candidate graph","Opened postings","Learned quantizer"])
ax.tick_params(axis="y",length=0,pad=5,labelsize=8)
for spine in ax.spines.values():spine.set_visible(False)
ax.set_title("Fixed first 12 held-out targets; known 1%, T=1,000, anchor set 1",fontsize=8,pad=8)
fig.subplots_adjust(left=.14,right=.99,top=.91,bottom=.04)
fig.savefig(F/"fixed_reconstructions.png",dpi=300);fig.savefig(F/"fixed_reconstructions.pdf")
plt.close(fig)
