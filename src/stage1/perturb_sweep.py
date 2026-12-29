"""Stage 1 §3.3c calibration — perturb A_T0 to a target L_keep and measure the
retrieval / retention cost, so the penalty ratio is chosen by MEASUREMENT (no training).

For ratio r in {0,0.2,0.5,1,2}: move the (normalized) text anchors along a direction
until mean_k (â_k-â_k0)ᵀ Σ_T (â_k-â_k0) == (r·σ)² (bisection on step size). Directions:
 (a) random per-anchor unit; (b) random combo of Σ_T's top-10 eigenvectors.
Then, with image side UNCHANGED: official-protocol COCO(+Flickr) R@1 (I2T/T2I),
5k-caption pooled-rep cosine retention (mean, bottom5%), and L_keep common/per-token split.
ratio=0 must reproduce bl_raw 51.0/37.7. random uses 3 seeds (averaged).
"""
from __future__ import annotations
import torch, torch.nn.functional as F
from src.evaluation.retrieval import retrieval_metrics_df, text_to_image_retrieval_metrics
from src.utils.checkpoint import load_alignment_layer
DEV="cuda"; FEAT="results/features"
BL=("results/alignment-Qwen_Qwen2.5_0.5B-vit_large_patch14_dinov2.lvd142m-"
    "qwen25_token_k512_seed42/(23, 23)_nan_seed42/checkpoints/checkpoint-epoch321.pth")
def load(p,k="features"):
    d=torch.load(p,map_location="cpu",weights_only=False,mmap=True); return d[k] if isinstance(d,dict) and k in d else d
@torch.no_grad()
def pooled(layer,feats,mask=None,bs=512):
    out=[]
    for i in range(0,feats.shape[0],bs):
        z=feats[i:i+bs].float().to(DEV); m=None if mask is None else mask[i:i+bs].to(DEV)
        out.append(layer(z,m).cpu())
    return torch.cat(out,0)
def lkeep_vec(a,a0,Sig):   # (K,D)->(K,)
    diff=a-a0; return (diff@Sig*diff).sum(-1)
def main():
    st=torch.load("results/features/stage1_cov_stats_Qwen_L23.pt",weights_only=False)
    Sig=st["Sigma_T"].float().to(DEV); mu=st["mu_hat"].float().to(DEV); sigma=st["sigma_mean"]
    A0=load_alignment_layer(torch.load(BL,map_location="cpu",weights_only=False)["alignment_text"],"text",DEV).eval().anchors.float()
    Ah0=F.normalize(A0,dim=-1); K,D=Ah0.shape
    evals,evecs=torch.linalg.eigh(Sig); V10=evecs[:,-10:]            # top-10 eigenvectors (D,10)
    ai=load_alignment_layer(torch.load(BL,map_location="cpu",weights_only=False)["alignment_image"],"image",DEV).eval()
    at=load_alignment_layer(torch.load(BL,map_location="cpu",weights_only=False)["alignment_text"],"text",DEV).eval()
    # data
    sets={}
    for nm,ip,tp,mp in [("coco",f"{FEAT}/vit_large_patch14_dinov2.lvd142m-coco_karpathy-eval-none_layer-23-r224.npy",
                          f"{FEAT}/Qwen_Qwen2.5_0.5B-coco_karpathy-eval-none_layer-23.npy",f"{FEAT}/Qwen_Qwen2.5_0.5B-coco_karpathy-eval-none_layer-23_mask.npy"),
                         ("flickr",f"{FEAT}/vit_large_patch14_dinov2.lvd142m-Flickr30kDataset-eval-none_layer-23-r224.npy",
                          f"{FEAT}/Qwen_Qwen2.5_0.5B-Flickr30kDataset-eval-none_layer-23.npy",f"{FEAT}/Qwen_Qwen2.5_0.5B-Flickr30kDataset-eval-none_layer-23_mask.npy")]:
        tf=torch.load(tp,map_location="cpu",weights_only=False,mmap=True)
        sets[nm]=dict(img=load(ip),txt=tf["features"],mask=load(mp,"mask"),df=tf["dataframe"].reset_index(drop=True),
                      ie=None)
    # image pooled once (unchanged)
    for nm in sets: sets[nm]["ie"]=pooled(ai,sets[nm]["img"])
    # retention set: 5000 COCO train captions
    rt=torch.load(f"{FEAT}/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23.npy",map_location="cpu",weights_only=False,mmap=True)
    r_txt,r_mask=rt["features"][:5000],load(f"{FEAT}/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23_mask.npy","mask")[:5000]
    r0=F.normalize(pooled(at,r_txt,r_mask).to(DEV),dim=-1)           # baseline pooled rep
    def set_anchors(a): at.anchors.data.copy_(a)
    def fit_t(d,target):
        lo,hi=0.0,5.0
        for _ in range(45):
            mid=(lo+hi)/2
            if lkeep_vec(F.normalize(Ah0+mid*d,dim=-1),Ah0,Sig).mean()<target: lo=mid
            else: hi=mid
        return (lo+hi)/2
    def mk_dir(kind,seed):
        g=torch.Generator(device=DEV).manual_seed(seed)
        if kind=="random": d=torch.randn(K,D,generator=g,device=DEV)
        else: d=torch.randn(K,10,generator=g,device=DEV)@V10.T
        return F.normalize(d,dim=-1)
    def retr(name):
        te=pooled(at,sets[name]["txt"],sets[name]["mask"]); df=sets[name]["df"]; ie=sets[name]["ie"]
        i2t=retrieval_metrics_df(ie,te,df=df,image_column="image_path")
        t2i=text_to_image_retrieval_metrics(te,ie,df=df,image_column="image_path")
        return 100*i2t["R@1"],100*t2i["R@1"]
    print(f"σ(anchor-within)={sigma:.4f} | top-10 eig share={100*evals[-10:].sum()/evals.sum():.1f}%")
    print(f"{'ratio':>5} {'dir':>7} {'tgt_Lk':>9} {'coco_I2T':>8} {'coco_T2I':>8} {'flk_I2T':>7} {'flk_T2I':>7} {'ret_mean':>8} {'ret_p5':>7} {'common%':>7}")
    for ratio in [0.0,0.2,0.5,1.0,2.0]:
        target=(ratio*sigma)**2
        dirs=["baseline"] if ratio==0 else ["random","eigen"]
        for kind in dirs:
            seeds=[0] if (ratio==0) else [0,1,2]
            agg={}
            for s in seeds:
                if ratio==0: a=Ah0.clone()
                else: d=mk_dir(kind,s); a=F.normalize(Ah0+fit_t(d,target)*d,dim=-1)
                set_anchors(a)
                ci,ct=retr("coco"); fi,ft=retr("flickr")
                rp=F.normalize(pooled(at,r_txt,r_mask).to(DEV),dim=-1); cosret=(r0*rp).sum(-1)
                diff=a-Ah0; common=((diff@mu)**2).mean(); total=lkeep_vec(a,Ah0,Sig).mean()
                for kk,vv in dict(ci=ci,ct=ct,fi=fi,ft=ft,rm=cosret.mean().item(),rp5=cosret.quantile(0.05).item(),
                                  cpct=(100*common/total).item() if total>0 else 0.0, lk=total.item()).items():
                    agg.setdefault(kk,[]).append(vv)
            m={k:sum(v)/len(v) for k,v in agg.items()}
            print(f"{ratio:>5.1f} {kind:>7} {m['lk']:>9.5f} {m['ci']:>8.1f} {m['ct']:>8.1f} {m['fi']:>7.1f} {m['ft']:>7.1f} {m['rm']:>8.3f} {m['rp5']:>7.3f} {m['cpct']:>7.1f}")
    set_anchors(Ah0)
if __name__=="__main__": main()
