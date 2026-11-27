"""Production-only guards for fused SITU + H256 + INT8 (act_mode=3).

No experimental binary or upstream package is imported. The numerical reference
uses the original SITU stage order and the normalized regular H4 Kronecker transform used by ConvRot.
"""
from __future__ import annotations
import ctypes,json,sys,traceback
from pathlib import Path
from upstream_readonly import ensure_upstream_readonly
ensure_upstream_readonly()
import torch
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/"src"))
import rdna2_hip_ops as hops
RESULT=REPO/"results/v3_situ_prologue_guards.json"

def reference(x,rotation,h):
    hidden,gate=x.chunk(2,-1)
    gated=gate.div(4.0).tanh().mul(4.0).mul(torch.sigmoid(gate))
    activated=hidden.div(25.0).tanh().mul(25.0).mul(gated)
    if rotation:
        activated=(activated.reshape(x.shape[0],activated.shape[-1]//256,256)@h).reshape_as(activated)
    s=(activated.abs().amax(-1,keepdim=True)/127.0).clamp_min(1e-30)
    q=(activated/s).round().clamp(-128,127).to(torch.int8)
    return q,s

def metrics(q,s,rq,rs):
    s=s.reshape(-1);rs=rs.reshape(-1)
    assert torch.equal(torch.isfinite(s),torch.isfinite(rs)),"finite mask"
    assert torch.equal(torch.isnan(s),torch.isnan(rs)),"NaN mask"
    finite=torch.isfinite(rs)
    d=q[finite].float()*s[finite,None]
    r=rq[finite].float()*rs[finite,None]
    err=d-r
    return {"finite_rows":int(finite.sum()),
            "q_match":float((q[finite]==rq[finite]).float().mean()),
            "scale_relative_error":float(((s[finite]-rs[finite]).abs()/rs[finite].abs().clamp_min(1e-30)).max()),
            "dequant_nrmse":float(err.square().mean().sqrt()/r.square().mean().sqrt().clamp_min(1e-30))}

def checked(x,rotation,h,rows,name):
    out=hops.hip_convrot256_quant(x,act_mode=3,do_convrot=rotation)
    assert out is not None,(name,"rejected supported input")
    q,s=out
    assert q.shape==(x.shape[0],x.shape[1]//2) and s.numel()==x.shape[0]
    assert q.dtype==torch.int8 and s.dtype==torch.float32
    rq,rs=reference(x,rotation,h)
    m=metrics(q,s,rq,rs)
    assert m["q_match"]>=.999,(name,m)
    assert m["scale_relative_error"]<=1e-4,(name,m)
    assert m["dequant_nrmse"]<=.001,(name,m)
    rows.append({"name":name,"shape":list(x.shape),"rotation":rotation,**m})
    return q,s

def run(rows):
    torch.manual_seed(20261127)
    torch.set_num_threads(2)
    # ConvRot uses the regular H4 (row sums 2), not the Sylvester H2 basis.
    h4=torch.tensor([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]],dtype=torch.float32)
    h=h4
    for _ in range(3):
        h=torch.kron(h,h4)
    h=(h/16).to("cuda")
    lib=ctypes.CDLL(str(REPO/"src/librdna2_diffusion.so"))
    raw=lib.rdna2_fused_convrot256_quant_launch
    raw.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*4+[ctypes.c_void_p]
    raw.restype=ctypes.c_int
    for m,k,std,rot in ((1,256,1.,True),(3,768,4.,True),(17,8192,1.,True),
                        (3,12288,32.,True),(3,4,1.,False),(5,260,4.,False)):
        x=torch.randn(m,2*k,device="cuda")*std
        q,s=checked(x,rot,h,rows,"finite")
        rq=torch.empty_like(q);rs=torch.empty_like(s)
        rc=raw(x.data_ptr(),rq.data_ptr(),rs.data_ptr(),m,k,3,int(rot),
               torch.cuda.current_stream().cuda_stream)
        assert rc==0 and torch.equal(q,rq) and torch.equal(s,rs),"raw/C++ mismatch"
        cpp=hops.get_extension().convrot_quant(x,3,rot)
        legacy=hops._ctypes_convrot256_quant(x,3,rot)
        assert cpp is not None and legacy is not None
        assert torch.equal(q,cpp[0]) and torch.equal(s,cpp[1]),"public/C++ mismatch"
        assert torch.equal(q,legacy[0]) and torch.equal(s,legacy[1]),"C++/ctypes mismatch"
        rows[-1]["raw_cpp_ctypes_bitwise"]=True
        if k==8192:
            q=q.clone();s=s.clone()
            for _ in range(16):
                q2,s2=hops.hip_convrot256_quant(x,3,rot)
                assert torch.equal(q,q2) and torch.equal(s,s2),"repeat"
            rows[-1]["repeat_equal_16"]=True
    checked(torch.zeros(3,512,device="cuda"),True,h,rows,"zero")
    values=torch.tensor([-float("inf"),-100.,-4.,0.,4.,100.,float("inf")],device="cuda")
    index=torch.arange(256,device="cuda")
    x=torch.cat((values[index%7],values[(index//7)%7])).repeat(3,1)
    for rot in (False,True):
        checked(x,rot,h,rows,"infinite_saturation")
    for half in (0,1):
        x=torch.randn(3,512,device="cuda")
        x[1,half*256+17]=float("nan")
        q,s=checked(x,True,h,rows,"nan_half_"+str(half))
        assert torch.isnan(s.reshape(-1)[1]) and torch.isfinite(s.reshape(-1)[[0,2]]).all()
    x=torch.randn(3,512,device="cuda")
    for bad in (x.cpu(),x.half(),x.bfloat16(),x.to(torch.int8),x[:,::2],x.unsqueeze(0),
                torch.empty(0,512,device="cuda"),torch.empty(3,0,device="cuda"),
                torch.empty(3,513,device="cuda"),torch.empty(3,514,device="cuda"),
                torch.empty(3,32768,device="cuda"),
                torch.empty(x.numel()+1,device="cuda")[1:].view_as(x)):
        assert hops.hip_convrot256_quant(bad,3,True) is None,("bad input",list(bad.shape),str(bad.dtype))
        assert hops.get_extension().convrot_quant(bad,3,True) is None,"C++ bad input"
        assert hops._ctypes_convrot256_quant(bad,3,True) is None,"ctypes bad input"
    for mode in (-1,4):
        assert hops.hip_convrot256_quant(x,mode,True) is None,("bad mode",mode)
        assert hops.get_extension().convrot_quant(x,mode,True) is None,"C++ bad mode"
        assert hops._ctypes_convrot256_quant(x,mode,True) is None,"ctypes bad mode"
    rows.append({"name":"layout_dtype_alignment_half_width_mode_rejection","pass":True})
    # Independent stream launches must use the active stream and retain input lifetime.
    torch.cuda.synchronize()
    streams=[torch.cuda.Stream(),torch.cuda.Stream()]
    pending=[]
    for i,stream in enumerate(streams):
        with torch.cuda.stream(stream):
            xx=torch.randn(7,512*(i+1),device="cuda")
            yy=hops.get_extension().convrot_quant(xx,3,True)
            assert yy is not None
            pending.append((xx,yy))
    torch.cuda.synchronize()
    for i,(xx,(q,s)) in enumerate(pending):
        rq,rs=reference(xx,True,h)
        m=metrics(q,s,rq,rs)
        assert m["q_match"]>=.999 and m["scale_relative_error"]<=1e-4 and m["dequant_nrmse"]<=.001,m
        rows.append({"name":"independent_stream","index":i,**m})

def main():
    rows=[];result={"pass":False,"rows":rows}
    try:
        run(rows)
        result["pass"]=True
        print("PASS: production SITU prologue boundaries, NaN/Inf, layout, repetition, streams")
    except Exception:
        result["error"]=traceback.format_exc()
        raise
    finally:
        RESULT.parent.mkdir(parents=True,exist_ok=True)
        RESULT.write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    main()
