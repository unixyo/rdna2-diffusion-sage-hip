"""Explicit serial-GPU accuracy/performance gate for the isolated RoPE candidate."""
import argparse,hashlib,json,statistics,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"bench"))
from upstream_readonly import ensure_upstream_readonly,runtime_environment
ensure_upstream_readonly()
ap=argparse.ArgumentParser()
ap.add_argument("--out",type=Path,required=True)
ap.add_argument("--full-model",action="store_true")
ap.add_argument("--modes",default="0,1,2,3,4,5,6,7,8")
ap.add_argument("--variant",default="hip_sage_v2",choices=["hip_sage_v2","hip_flash_v2","hip_sage_v3","hip_flash_v3"])
args=ap.parse_args()
out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
runtime=runtime_environment(out)
import torch
from fused_rope import rope,install
from bench_idol_50step_ab import LAB,make_sdpa,attention_metadata
sys.path[:0]=[str(LAB),str(LAB/"upstream"),str(LAB/"scripts")]
import idol.models.layers as layers
original=layers.apply_rotary_emb
torch.set_num_threads(2)
torch.manual_seed(20261103)
modes=[int(x) for x in args.modes.split(",")]
if not modes or any(m not in range(9) for m in modes):
    raise SystemExit("--modes must select values in 0..8")
component_modes={0:(0,0),1:(1,1),2:(2,2),3:(0,1),4:(0,2),5:(1,0),6:(1,2),7:(2,0),8:(2,1)}
attention_runtime=attention_metadata(args.variant)
result={"experiment":"FP16 -> FP32 complex RoPE -> FP16 fusion",
        "production_modified":False,"runtime":runtime,"build":json.loads(Path(__file__).with_name("build.json").read_text()),
        "selected_attention_library":attention_runtime["selected_attention_library"],
        "attention_runtime":attention_runtime,"arithmetic_components":component_modes,
        "initial_failed_result":"results/v3_idol_rope_gate/result.json",
        "cases":[],"guard_cases":{},"full_model":[]}
eligible={m:True for m in modes}
def store():
    (out/"result.json").write_text(json.dumps(result,indent=2)+"\n")
def error(a,b):
    if a is None:return {"bitwise_eq":False,"rejected":True}
    af,bf=a.float(),b.float()
    finite=torch.isfinite(af)&torch.isfinite(bf)
    delta=(af[finite]-bf[finite])
    return {"bitwise_eq":bool(torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))),
            "max_abs":float(delta.abs().max().item()) if delta.numel() else 0.,
            "rmse":float(delta.square().mean().sqrt().item()) if delta.numel() else 0.,
            "same_nan":bool(torch.equal(torch.isnan(a),torch.isnan(b))),
            "same_posinf":bool(torch.equal(torch.isposinf(a),torch.isposinf(b))),
            "same_neginf":bool(torch.equal(torch.isneginf(a),torch.isneginf(b)))}
def arithmetic_diagnostic(x,freqs,y,ref):
    # Preserve exact operands/half bit patterns for a bounded CPU diagnosis if
    # the independent contraction matrix still cannot reproduce installed Torch.
    different=y.contiguous().view(torch.int16)!=ref.contiguous().view(torch.int16)
    counts={"real":int(different[...,0::2].sum().item()),
            "imag":int(different[...,1::2].sum().item())}
    positions=different.nonzero()[:4].cpu().tolist()
    samples=[]
    for b,n,h,d in positions:
        d0=d//2*2
        z=x[b,n,h,d0:d0+2].contiguous()
        f=freqs[0 if freqs.shape[0]==1 else b,
                0 if freqs.shape[1]==1 else n,
                0 if freqs.shape[2]==1 else h,d//2]
        f_pair=torch.view_as_real(f).contiguous()
        samples.append({"index":[b,n,h,d],"x_fp16":z.float().cpu().tolist(),
            "x_bits_u16":[int(v)&65535 for v in z.view(torch.int16).cpu().tolist()],
            "phase_fp32":f_pair.cpu().tolist(),
            "phase_bits_u32":[int(v)&4294967295 for v in f_pair.view(torch.int32).cpu().tolist()],
            "reference_fp16":ref[b,n,h,d0:d0+2].float().cpu().tolist(),
            "candidate_fp16":y[b,n,h,d0:d0+2].float().cpu().tolist(),
            "reference_bits_u16":[int(v)&65535 for v in ref[b,n,h,d0:d0+2].contiguous().view(torch.int16).cpu().tolist()],
            "candidate_bits_u16":[int(v)&65535 for v in y[b,n,h,d0:d0+2].contiguous().view(torch.int16).cpu().tolist()]})
    return {"component_mismatches":counts,"first_samples":samples}

def timing(fn,repeats=20):
    for _ in range(5):fn()
    events=[];walls=[]
    for _ in range(3):
        torch.cuda.synchronize()
        start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        t=time.perf_counter();start.record()
        for _ in range(repeats):fn()
        end.record();end.synchronize()
        walls.append((time.perf_counter()-t)*1000/repeats)
        events.append(start.elapsed_time(end)/repeats)
    return {"gpu_median_ms":statistics.median(events),"wall_median_ms":statistics.median(walls),
            "gpu_samples_ms":events,"wall_samples_ms":walls}
with torch.no_grad():
    for n in (1,127,129,4101,8192,12294):
        packed=torch.randn(1,n,3,16,64,device="cuda",dtype=torch.float16)
        x=packed[:,:,1]
        phase=torch.randn(1,n,16,32,device="cuda")*30
        freqs=torch.polar(torch.ones_like(phase),phase)
        ref=original(x,freqs)
        row={"B":1,"N":n,"H":16,"D":64,"input_stride":list(x.stride()),"arithmetic":{}}
        if n>=4101:row["baseline"]=timing(lambda:original(x,freqs))
        for mode in modes:
            y=rope(x,freqs,mode)
            e=error(y,ref);eligible[mode]&=e["bitwise_eq"]
            item={"error":e}
            if not e["bitwise_eq"]:
                item["arithmetic_diagnostic"]=arithmetic_diagnostic(x,freqs,y,ref)
            if n>=4101:
                item["timing"]=timing(lambda:rope(x,freqs,mode))
                item["wall_speedup"]=row["baseline"]["wall_median_ms"]/item["timing"]["wall_median_ms"]
            row["arithmetic"][str(mode)]=item
        result["cases"].append(row);store()
        print("ROPE_CASE",json.dumps(row),flush=True)
    # Broadcast, repeated launch, non-finite, dtype, device and alignment guards.
    x=torch.randn(2,129,16,64,device="cuda",dtype=torch.float16)
    phase=torch.randn(1,1,1,32,device="cuda")
    freqs=torch.polar(torch.ones_like(phase),phase)
    ref=original(x,freqs)
    for mode in modes:
        y=rope(x,freqs,mode);e=error(y,ref)
        repeated=error(rope(x,freqs,mode),y)["bitwise_eq"]
        eligible[mode]&=e["bitwise_eq"] and repeated
        result["guard_cases"][f"broadcast_repeat_mode{mode}"]={"error":e,"repeat_bitwise":repeated}
    nonfinite=x.clone()
    nonfinite[0,0,0,:3]=torch.tensor([float("nan"),float("inf"),-float("inf")],device="cuda",dtype=torch.float16)
    ref=original(nonfinite,freqs)
    for mode in modes:
        e=error(rope(nonfinite,freqs,mode),ref)
        eligible[mode]&=e["same_nan"] and e["same_posinf"] and e["same_neginf"]
        result["guard_cases"][f"nonfinite_mode{mode}"]=e
    storage=torch.empty(x.numel()+1,device="cuda",dtype=torch.float16)
    unaligned=storage[1:].reshape(x.shape)
    invalid={
        "cpu":rope(x.cpu(),freqs.cpu()),
        "bf16":rope(x.to(torch.bfloat16),freqs),
        "real_freqs":rope(x,torch.view_as_real(freqs)),
        "wrong_head_dim":rope(x[...,:32],freqs),
        "unaligned":rope(unaligned,freqs),
        "wrong_broadcast":rope(x,torch.empty(1,1,3,32,device="cuda",dtype=torch.complex64)),
    }
    result["guard_cases"]["unsupported_return_none"]={k:v is None for k,v in invalid.items()}
    store()
    assert all(v is None for v in invalid.values()), result["guard_cases"]["unsupported_return_none"]
    result["micro_bitwise_modes"]=[m for m,v in eligible.items() if v];store()
    if args.full_model and result["micro_bitwise_modes"]:
        from safetensors.torch import load_file
        from tensordict import TensorDict
        from idol.models import LatentSeqMMFlowModel
        import scripts.rdna2_sage_attention as sage
        cfg=json.loads((LAB/"weights/authorized-local/config.json").read_text())["denoiser"]["args"]
        model=LatentSeqMMFlowModel(**cfg)
        model.load_state_dict(load_file(str(LAB/"weights/authorized-local/denoiser.safetensors")),strict=True)
        model.eval().requires_grad_(False).to("cuda")
        layers.ATTN_BACKEND="sage_rdna2";sage.sdpa=make_sdpa(args.variant)
        torch.manual_seed(20261103)
        noise=TensorDict({"latent":torch.randn(1,model.q_token_length,model.in_channels,device="cuda"),
                         "camera":torch.randn(1,1,model.cam_channels,device="cuda")},batch_size=1,device="cuda")
        cond=TensorDict({"feature1":torch.randn(1,4101,cfg["cond_channels"],device="cuda"),
                        "feature2":torch.randn(1,4101,cfg["cond2_channels"],device="cuda")},batch_size=1,device="cuda")
        t=torch.tensor([500.],device="cuda")
        ref=model(noise,t,cond)
        baseline=timing(lambda:model(noise,t,cond),repeats=2)
        result["full_model_baseline"]=baseline
        for mode in result["micro_bitwise_modes"]:
            with install(mode) as hits:
                y=model(noise,t,cond)
                row={"arithmetic":mode,"outputs":{key:error(y[key],ref[key]) for key in ("latent","camera")},
                     "hits_after_parity":dict(hits)}
                row["timing"]=timing(lambda:model(noise,t,cond),repeats=2)
                row["wall_speedup"]=baseline["wall_median_ms"]/row["timing"]["wall_median_ms"]
                row["hits"]=dict(hits)
            row["bitwise_eq"]=all(e["bitwise_eq"] for e in row["outputs"].values())
            eligible[mode]&=row["bitwise_eq"]
            result["full_model"].append(row);store()
            print("ROPE_MODEL",json.dumps(row),flush=True)
result["eligible_modes"]=[m for m,v in eligible.items() if v]
result["full_model_requested"]=args.full_model
if args.full_model and not result["micro_bitwise_modes"]:
    result["full_model_skipped_reason"]="No micro-byte-exact arithmetic mode; do not spend GPU time loading or timing the model."
result["status"]="parity_pass_E2E_not_yet_measured" if result["eligible_modes"] else "rejected_parity"
store()
print("ROPE_GATE",json.dumps({"eligible_modes":result["eligible_modes"],"status":result["status"]}),flush=True)
if not result["eligible_modes"]:
    raise SystemExit(2)
