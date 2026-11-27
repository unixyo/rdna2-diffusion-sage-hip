#!/usr/bin/env python3
"""CPU-only HIP schedule candidate builder with the production resource gate."""
import hashlib,json,os,pathlib,re,subprocess
HERE=pathlib.Path(__file__).resolve().parent
os.nice(10)
names=["v3_bm128","v3_unroll2","d64_v2_lds32","d64_v2_lds32_u2","d64_v2_unroll2"]
rows=[]
for name in names:
    source=HERE/(name+".hip")
    cmd=["hipcc","-O3","--offload-arch=gfx1030","-shared","-fPIC","-Rpass-analysis=kernel-resource-usage",str(source),"-o",str(HERE/("lib"+name+".so"))]
    p=subprocess.run(cmd,capture_output=True,text=True)
    log=p.stdout+p.stderr
    (HERE/(name+"_build.log")).write_text(log)
    bad=bool(re.search(r"(?:VGPRs Spill|SGPRs Spill): [1-9]|ScratchSize \[bytes/lane\]: [1-9]|warning:",log,re.I))
    kernels=len(re.findall("Function Name:",log))
    row={"name":name,"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"returncode":p.returncode,"kernels":kernels,"gate_pass":p.returncode==0 and kernels>0 and not bad,"log":str(HERE/(name+"_build.log"))}
    if p.returncode: row["error_tail"]=log[-4000:]
    rows.append(row)
    (HERE/"build_results.json").write_text(json.dumps(rows,indent=2))
    print(json.dumps(row),flush=True)
