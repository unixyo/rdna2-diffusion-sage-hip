"""Isolated SITU -> H256 rotation -> rowwise INT8 candidate gate and microbench.

Run only under the root GPU queue, using the MOSS Python environment.
This never changes production dispatch and never writes upstream labs.
"""
from __future__ import annotations
import argparse, ctypes, hashlib, json, math, random, statistics, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from upstream_readonly import ensure_upstream_readonly, runtime_environment
ensure_upstream_readonly()
parser = argparse.ArgumentParser()
parser.add_argument("--out", default="results/v3_situ_prologue_micro.json")
parser.add_argument("--library", default="experiments/v3_situ_prologue/libdiffusion_situ.so")
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--samples", type=int, default=9)
parser.add_argument("--inner", type=int, default=5)
parser.add_argument("--gate-only", action="store_true")
args = parser.parse_args()
out = (ROOT / args.out).resolve()
environment = runtime_environment(out.parent / (out.stem + "_runtime"))
import torch
LAB = Path.home() / "DevSpace/moss-image-rdna2-lab01"
sys.path.insert(0, str(LAB / "runtime/ComfyUI"))
from comfy_kitchen.backends.eager import quantization as eager

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class Raw:
    def __init__(self, path):
        self.path = path.resolve()
        self.lib = ctypes.CDLL(str(self.path))
        self.fn = self.lib.rdna2_fused_convrot256_quant_launch
        self.fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        self.fn.restype = ctypes.c_int

    def launch(self, x, y, scale, m, k, mode, rotation):
        return self.fn(x.data_ptr(), y.data_ptr(), scale.data_ptr(), m, k, mode,
                       int(rotation), torch.cuda.current_stream().cuda_stream)

    def prepare(self, x, mode=3, rotation=True):
        if (not isinstance(x, torch.Tensor) or not x.is_cuda or x.dtype != torch.float32
                or x.ndim != 2 or not x.is_contiguous() or x.data_ptr() % 16
                or mode not in (0, 1, 2, 3)):
            return None
        m, width = x.shape
        if mode in (1, 3):
            if width % 2:
                return None
            k = width // 2
        else:
            k = width
        if m <= 0 or k <= 0 or k > 12288 or k % (256 if rotation else 4):
            return None
        y = torch.empty((m, k), device=x.device, dtype=torch.int8)
        scale = torch.empty(m, device=x.device, dtype=torch.float32)
        def call():
            rc = self.launch(x, y, scale, m, k, mode, rotation)
            if rc:
                raise RuntimeError(f"SITU raw launch returned {rc}")
            return y, scale
        return call

    def __call__(self, x, mode=3, rotation=True):
        call = self.prepare(x, mode, rotation)
        return None if call is None else call()

candidate = Raw(ROOT / args.library)
production = Raw(ROOT / "src/librdna2_diffusion.so")
h256 = eager._build_hadamard(256, device="cuda", dtype=torch.float32)

def reference(x, rotation=True):
    a = eager._apply_input_act(x, "situ", None, 0.0)
    if rotation:
        a = eager._rotate_activation(a, h256, 256)
    q, s = eager.quantize_int8_rowwise(a.reshape(-1, a.shape[-1]))
    return q, s.float().reshape(-1).contiguous()

def compare(q, s, rq, rs):
    finite = torch.isfinite(rs) & torch.isfinite(s)
    assert torch.equal(torch.isfinite(s), torch.isfinite(rs)), "scale finite-mask mismatch"
    assert torch.equal(torch.isnan(s), torch.isnan(rs)), "scale NaN-mask mismatch"
    if not bool(finite.any()):
        return {"finite_rows": 0, "q_match": None, "scale_relative_error": None,
                "dequant_nrmse": None, "max_abs": None}
    q, rq, s, rs = q[finite], rq[finite], s[finite], rs[finite]
    d = q.float() * s[:, None]
    r = rq.float() * rs[:, None]
    err = d - r
    return {"finite_rows": int(finite.sum().item()),
            "q_match": float((q == rq).float().mean().item()),
            "scale_relative_error": float(((s-rs).abs() / rs.abs().clamp_min(1e-30)).max().item()),
            "dequant_nrmse": float((err.square().mean().sqrt() /
                                      r.square().mean().sqrt().clamp_min(1e-30)).item()),
            "max_abs": float(err.abs().max().item())}

rows = []
result = {"pass": False, "environment": environment, "torch": torch.__version__,
          "device": torch.cuda.get_device_name(), "candidate": {
              "path": str(candidate.path), "sha256": sha(candidate.path),
              "source_sha256": sha(ROOT / "experiments/v3_situ_prologue/diffusion_situ.hip")},
          "production_library_sha256": sha(production.path),
          "formula": "(4*tanh(gate/4)*sigmoid(gate))*(25*tanh(hidden/25)); [hidden|gate]",
          "gates": {"q_match_min": .999, "scale_relative_error_max": 1e-4,
                    "dequant_nrmse_max": .001}, "rows": rows, "timings": []}

def checked(name, x, rotation=True, repeat=False):
    got = candidate(x, rotation=rotation)
    assert got is not None, name
    q, s = got
    rq, rs = reference(x, rotation)
    m = compare(q, s, rq, rs)
    if m["finite_rows"]:
        assert m["q_match"] >= .999, (name, m)
        assert m["scale_relative_error"] <= 1e-4, (name, m)
        assert m["dequant_nrmse"] <= .001, (name, m)
    row = {"name": name, "shape": list(x.shape), "rotation": rotation, **m}
    if repeat:
        for _ in range(16):
            q2, s2 = candidate(x, rotation=rotation)
            assert torch.equal(q, q2) and torch.equal(s, s2), "non-deterministic output"
        row["repeat_equal_16"] = True
    rows.append(row)
    print(json.dumps(row), flush=True)
    return got, (rq, rs)

def run():
    torch.set_num_threads(2)
    torch.manual_seed(20261127)
    # Rotation group boundaries, maximum accepted width, and non-rotation vector tails.
    for m, k, std, rot in ((1,256,1.,True),(3,768,4.,True),(17,8192,1.,True),
                           (3,12288,32.,True),(3,4,1.,False),(5,260,4.,False),
                           (3,8192,32.,False)):
        checked("finite", torch.randn(m,k*2,device="cuda")*std, rot, k==8192 and rot)
    checked("zero", torch.zeros(3,512,device="cuda"), True, True)
    # SITU is bounded even when the hidden/gate inputs are infinite.
    values = torch.tensor([-math.inf,-torch.finfo(torch.float32).max,-100.,-88.,-4.,
                           -0.,0.,4.,88.,100.,torch.finfo(torch.float32).max,math.inf],
                          device="cuda", dtype=torch.float32)
    idx = torch.arange(256,device="cuda")
    hidden = values[idx % values.numel()]
    gate = values[(idx // values.numel()) % values.numel()]
    inf_input = torch.cat((hidden, gate)).repeat(3,1)
    for rot in (False, True):
        checked("finite_and_inf_saturation", inf_input, rot)
    for half in (0,1):
        x = torch.randn(3,512,device="cuda")
        x[1,half*256+17] = math.nan
        for rot in (False,True):
            got, ref = checked(f"nan_half_{half}", x, rot)
            assert torch.isnan(got[1][1]) and torch.isfinite(got[1][[0,2]]).all()
    # New instantiation must leave all pre-existing arithmetic paths bitwise unchanged.
    for mode in (0,1,2):
        for k in (256,8192):
            for rot in (False,True):
                x = torch.randn(3,k*(2 if mode==1 else 1),device="cuda")
                q, s = candidate(x,mode,rot)
                rq, rs = production(x,mode,rot)
                assert torch.equal(q,rq) and torch.equal(s,rs), ("old-mode drift",mode,k,rot)
                rows.append({"name":"old_mode_bitwise","mode":mode,"k":k,
                             "rotation":rot,"bitwise_equal":True})
    x = torch.randn(3,512,device="cuda")
    bads = (x.cpu(),x.half(),x.bfloat16(),x.to(torch.int8),x[:,::2],
            torch.empty(0,512,device="cuda"),torch.empty(3,0,device="cuda"),
            torch.empty(3,513,device="cuda"),torch.empty(3,514,device="cuda"),
            torch.empty(3,32768,device="cuda"),
            torch.empty(x.numel()+1,device="cuda")[1:].view_as(x),x.unsqueeze(0))
    for bad in bads:
        assert candidate(bad) is None, ("wrapper accepted",list(bad.shape),str(bad.dtype))
    q = torch.empty(3,256,device="cuda",dtype=torch.int8)
    s = torch.empty(3,device="cuda")
    for m,k,mode,rot,expected in ((0,256,3,1,-1),(3,0,3,1,-1),(3,16384,3,1,-1),
                                 (3,257,3,1,-1),(3,258,3,0,-1),(3,256,4,1,-2)):
        rc = candidate.launch(x,q,s,m,k,mode,rot)
        assert rc==expected,("raw rejection",m,k,mode,rot,rc)
    mx=torch.empty(x.numel()+1,device="cuda")[1:].view_as(x)
    mq=torch.empty(q.numel()+1,device="cuda",dtype=torch.int8)[1:].view_as(q)
    assert candidate.launch(mx,q,s,3,256,3,1)==-4
    assert candidate.launch(x,mq,s,3,256,3,1)==-4
    rows.append({"name":"rejected_layout_dtype_shape_alignment","wrapper_cases":len(bads),
                 "raw_cases":8,"pass":True})
    if args.gate_only:
        return
    rng = random.Random(20261127)
    for m in (1061,3493):
        x = torch.randn(m,16384,device="cuda")
        checked("actual_shape",x,True)
        fused = candidate.prepare(x,3,True)
        funcs = {"original_eager":lambda: reference(x,True),"fused_situ":fused}
        samples = {name:[] for name in funcs}
        walls = {name:[] for name in funcs}
        order_log=[]
        for fn in funcs.values():
            for _ in range(6): fn()
        torch.cuda.synchronize()
        for round_id in range(args.rounds):
            for sample_id in range(args.samples):
                order=list(funcs)
                rng.shuffle(order)
                order_log.append(order)
                for name in order:
                    start=torch.cuda.Event(enable_timing=True)
                    stop=torch.cuda.Event(enable_timing=True)
                    t0=time.perf_counter()
                    start.record()
                    for _ in range(args.inner): funcs[name]()
                    stop.record()
                    stop.synchronize()
                    walls[name].append((time.perf_counter()-t0)*1000/args.inner)
                    samples[name].append(start.elapsed_time(stop)/args.inner)
        timing={"m":m,"input_k":16384,"output_k":8192,"rounds":args.rounds,
                "samples_per_round":args.samples,"inner":args.inner,"order":order_log,
                "gpu_ms_samples":samples,"wall_ms_samples":walls,
                "gpu_ms_median":{n:statistics.median(v) for n,v in samples.items()},
                "wall_ms_median":{n:statistics.median(v) for n,v in walls.items()}}
        timing["gpu_speedup"]=timing["gpu_ms_median"]["original_eager"]/timing["gpu_ms_median"]["fused_situ"]
        result["timings"].append(timing)
        print(json.dumps({k:v for k,v in timing.items() if k not in
                          ("order","gpu_ms_samples","wall_ms_samples")}),flush=True)

try:
    run()
    result["pass"]=True
except Exception:
    result["error"]=traceback.format_exc()
    raise
finally:
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(f"Result: {out}",flush=True)
