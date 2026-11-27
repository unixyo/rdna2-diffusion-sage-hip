#!/usr/bin/env python3
"""CPU-only causal nonfinite-key guard builds, both query tile sizes."""
import hashlib,json,os,re,subprocess,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
os.environ["HIP_VISIBLE_DEVICES"]="-1";os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.nice(10)
cores=os.sched_getaffinity(0).intersection({12,13,14,15})
if cores:os.sched_setaffinity(0,cores)
specs=[("v3_nan_guard",HERE/"v3_nan_guard.hip","/usr/bin/hipcc"),
       ("v3_bm128_nan_guard",HERE/"v3_bm128_nan_guard.hip","/usr/bin/hipcc")]
rows=[]
for name,source,compiler in specs:
    cmd=[compiler,"-O3","--offload-arch=gfx1030","-shared","-fPIC","-Rpass-analysis=kernel-resource-usage",str(source),"-o",str(HERE/("lib"+name+".so"))]
    p=subprocess.run(cmd,capture_output=True,text=True)
    log=p.stdout+p.stderr;(HERE/(name+"_build.log")).write_text(log)
    bad=bool(re.search(r"(?:VGPRs Spill|SGPRs Spill): [1-9]|ScratchSize \[bytes/lane\]: [1-9]|warning:",log,re.I))
    row={"name":name,"compiler":compiler,"source":str(source),"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"returncode":p.returncode,"kernels":log.count("Function Name:"),"gate_pass":p.returncode==0 and "Function Name:" in log and not bad,"log":str(HERE/(name+"_build.log"))}
    if p.returncode:row["error_tail"]=log[-4000:]
    rows.append(row);(HERE/"nan_guard_build_results.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(json.dumps(row),flush=True)
