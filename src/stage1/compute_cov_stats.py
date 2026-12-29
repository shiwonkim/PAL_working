"""Stage 1 §3.3c — precompute Σ_T, μ̂, σ, δ for the aud_txtcov anchor penalty.

Over COCO-train Qwen layer-23 caption tokens, in the SAME space the checkpoint's
text layer compares to anchors (feature_transform applied; identity for bl_raw),
using ONLY non-padding tokens (mask==1) — the same set training pooling sees.

  Σ_T = E[x̂ x̂ᵀ]  (896², ℓ2-normalized tokens, NO trace-norm)
  μ̂   = E[x̂]
  per-anchor cos std: std_x(â_k·x̂); σ = mean_k std_k  (also RMS + global)
  δ   = 0.2 σ
Reports A_T0 anchor norms and Σ_T eigenvalue spread. Saves stats for the trainer.
"""
from __future__ import annotations
import argparse, torch, torch.nn.functional as F
from src.utils.checkpoint import load_alignment_layer

CACHE="results/features/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23.npy"
MASK="results/features/Qwen_Qwen2.5_0.5B-CocoCaptionDataset-train-none_layer-23_mask.npy"
BL=("results/alignment-Qwen_Qwen2.5_0.5B-vit_large_patch14_dinov2.lvd142m-"
    "qwen25_token_k512_seed42/(23, 23)_nan_seed42/checkpoints/checkpoint-epoch321.pth")

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(); p.add_argument("--n_caps",type=int,default=50000)
    p.add_argument("--out",default="results/features/stage1_cov_stats_Qwen_L23.pt"); a=p.parse_args()
    dev="cuda"
    at=load_alignment_layer(torch.load(BL,map_location="cpu",weights_only=False)["alignment_text"],"text",dev).eval()
    A=at.anchors.float()                       # (512,896) raw
    Ahat=F.normalize(A,dim=-1)                 # normalized anchors
    K,D=A.shape
    d=torch.load(CACHE,map_location="cpu",weights_only=False,mmap=True)
    feats=d["features"] if isinstance(d,dict) and "features" in d else d
    md=torch.load(MASK,map_location="cpu",weights_only=False,mmap=True)
    mask=md["mask"] if isinstance(md,dict) and "mask" in md else md
    N=min(a.n_caps,feats.shape[0])
    S=torch.zeros(D,D,device=dev); musum=torch.zeros(D,device=dev); ntok=0
    cos_sum=torch.zeros(K,device=dev); cos_sq=torch.zeros(K,device=dev)
    for i in range(0,N,2048):
        f=feats[i:i+2048].float().to(dev); m=mask[i:i+2048].bool().to(dev)
        x=f[m]                                 # (nvalid, D) non-padding only
        x=at._apply_feature_transform(x)       # anchor space (identity for bl_raw)
        xh=F.normalize(x,dim=-1)
        S+=xh.T@xh; musum+=xh.sum(0); ntok+=xh.shape[0]
        c=xh@Ahat.T                            # (nvalid,K) token-anchor cosines
        cos_sum+=c.sum(0); cos_sq+=(c*c).sum(0)
    Sigma=S/ntok; mu=musum/ntok
    cmean=cos_sum/ntok; cvar=(cos_sq/ntok-cmean**2).clamp(min=0); cstd=cvar.sqrt()
    sigma_mean=cstd.mean().item(); sigma_rms=(cstd**2).mean().sqrt().item()
    gmean=cos_sum.sum().item()/(ntok*K); gvar=cos_sq.sum().item()/(ntok*K)-gmean**2
    sigma_global=gvar**0.5
    delta=0.2*sigma_mean
    evals=torch.linalg.eigvalsh(Sigma).flip(0)   # desc
    tot=evals.sum().item()
    norms=A.norm(dim=1)
    print(f"[tokens used] {ntok:,} valid (from {N:,} captions)")
    print(f"[σ within-anchor] mean={sigma_mean:.4f}  RMS={sigma_rms:.4f}  | [σ global/pooled]={sigma_global:.4f}")
    print(f"[δ = 0.2·σ_mean] = {delta:.4f}   (audio-side ref 0.037)")
    print(f"[A_T0 anchor norm] mean={norms.mean():.3f} min={norms.min():.3f} max={norms.max():.3f}")
    print(f"[Σ_T eigs] top1={evals[0]/tot*100:.1f}%  top10={evals[:10].sum()/tot*100:.1f}%  top100={evals[:100].sum()/tot*100:.1f}%  trace={tot:.3f}")
    torch.save({"Sigma_T":Sigma.cpu(),"mu_hat":mu.cpu(),"A_T0_hat":Ahat.cpu(),
                "sigma_mean":sigma_mean,"sigma_rms":sigma_rms,"sigma_global":sigma_global,
                "delta":delta,"n_caps":N,"n_tok":ntok},a.out)
    print("saved:",a.out)

if __name__=="__main__": main()
