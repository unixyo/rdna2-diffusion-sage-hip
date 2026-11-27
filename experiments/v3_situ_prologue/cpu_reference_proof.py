import os
"""CPU-only proof of the correct regular ConvRot reference and guard repair."""
from pathlib import Path
import hashlib,json,os,shutil,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"bench"))
from upstream_readonly import ensure_upstream_readonly
ensure_upstream_readonly()
os.environ.pop("HIP_VISIBLE_DEVICES",None)
os.environ["CUDA_VISIBLE_DEVICES"]=""
snapshot=Path(__file__).resolve().parent/"failed_sylvester_guard"
snapshot.mkdir(exist_ok=True)
paths={"test_situ_prologue_v3.py":ROOT/"bench/test_situ_prologue_v3.py",
       "result.json":ROOT/"results/v3_situ_prologue_guards.json",
       "stderr.txt":ROOT/"results/v3_gpu_queue_13/02_final_all_guards.stderr.txt"}
hashes={}
for name,path in paths.items():
    if not (snapshot/name).exists():
        shutil.copyfile(path,snapshot/name)
    hashes[name]=hashlib.sha256((snapshot/name).read_bytes()).hexdigest()
(snapshot/"manifest.json").write_text(json.dumps(hashes,indent=2)+"\n")
import torch
sys.path.insert(0,os.path.expanduser("~/DevSpace/moss-image-rdna2-lab01/runtime/ComfyUI"))
from comfy_kitchen.backends.eager import quantization as eager
torch.set_num_threads(2)
torch.manual_seed(20261127)
h4=torch.tensor([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]],dtype=torch.float32)
correct=h4
for _ in range(3):correct=torch.kron(correct,h4)
correct=correct/16.0
actual=eager._build_hadamard(256,device="cpu",dtype=torch.float32)
assert torch.equal(correct,actual)
# The regular transform preserves the all-ones vector; Sylvester does not.
ones=torch.ones(1,256)
assert torch.equal(ones@actual,ones)
rows=[]
for m,k,std,rot in ((1,256,1.,True),(3,768,4.,True),(3,4,1.,False)):
    x=torch.randn(m,2*k)*std
    hidden,gate=x.chunk(2,-1)
    gated=gate.div(4.).tanh().mul(4.).mul(torch.sigmoid(gate))
    activation=hidden.div(25.).tanh().mul(25.).mul(gated)
    original=eager._apply_input_act(x,"situ",None,0.)
    assert torch.equal(activation,original)
    if rot:
        activation=(activation.reshape(m,k//256,256)@correct).reshape_as(activation)
        original=eager._rotate_activation(original,actual,256)
        assert torch.equal(activation,original)
    scale=(activation.abs().amax(-1,keepdim=True)/127.).clamp_min(1e-30)
    q=(activation/scale).round().clamp(-128,127).to(torch.int8)
    rq,rs=eager.quantize_int8_rowwise(original)
    assert torch.equal(scale,rs) and torch.equal(q,rq)
    rows.append({"shape":[m,k*2],"rotation":rot,"activation_bitwise":True,
                 "rotation_bitwise":True,"scale_quant_bitwise":True})
zero=torch.zeros(3,512)
z=eager._apply_input_act(zero,"situ",None,0.)
z=eager._rotate_activation(z,actual,256)
zq,zs=eager.quantize_int8_rowwise(z)
assert torch.equal(zs,torch.full_like(zs,1e-30)) and not torch.count_nonzero(zq)
result={"pass":True,"gpu_execution":False,"snapshot_sha256":hashes,
        "cause":"Test reference used Sylvester H256; upstream and HIP use regular H4^tensor4/16.",
        "correct_h256_bitwise_equal_upstream":True,"regular_all_ones_invariant":True,
        "zero_scale_floor":float(zs[0,0]),"zero_q_all_zero":True,"rows":rows}
(ROOT/"results/v3_situ_reference_cpu_proof.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
