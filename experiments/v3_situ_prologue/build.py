#!/usr/bin/env python3
"""CPU-only build for approximate-track MOSS SITU prologue."""
import hashlib,json,os,re,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.environ["HIP_VISIBLE_DEVICES"]="-1";os.nice(10)
cores=os.sched_getaffinity(0).intersection({12,13,14,15})
if cores:os.sched_setaffinity(0,cores)
src=HERE/"diffusion_situ.hip";lib=HERE/"libdiffusion_situ.so";logpath=HERE/"build.log"
cmd=["/usr/bin/hipcc","-O3","--offload-arch=gfx1030","-shared","-fPIC","-Rpass-analysis=kernel-resource-usage",str(src),"-o",str(lib)]
p=subprocess.run(cmd,capture_output=True,text=True)
log=p.stdout+p.stderr;logpath.write_text(log)
bad=bool(re.search(r"(?:VGPRs Spill|SGPRs Spill): [1-9]|ScratchSize \[bytes/lane\]: [1-9]|warning:",log,re.I))
row={"source_sha256":hashlib.sha256(src.read_bytes()).hexdigest(),"library_sha256":hashlib.sha256(lib.read_bytes()).hexdigest() if lib.exists() else None,
     "returncode":p.returncode,"kernels":log.count("Function Name:"),
     "gate_pass":p.returncode==0 and "Function Name:" in log and not bad,
     "base_source_sha256":"a8334b35d806967a740f3595e5cfdd373a81a7cb80083760e6bc340a3cb1914a","log":str(logpath)}
if p.returncode:row["error_tail"]=log[-3000:]
(HERE/"build_results.json").write_text(json.dumps(row,indent=2)+"\n")
print(json.dumps(row),flush=True)
if not row["gate_pass"]:raise SystemExit(1)
