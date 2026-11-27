#!/usr/bin/env python3
"""Build only new/unloaded selected attention libraries; preserve v2 baselines."""
import hashlib,json,os,re,shutil,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
os.environ["HIP_VISIBLE_DEVICES"]="-1"
os.nice(10)
cores=os.sched_getaffinity(0).intersection({12,13,14,15})
if cores:os.sched_setaffinity(0,cores)
snap=HERE/"baseline_snapshot";snap.mkdir(exist_ok=True)
saved={}
for name in ("rdna2_sage_flash_d64_v2.hip","librdna2_sage_flash_d64_v2.so","librdna2_attention_v3.so"):
    src=ROOT/"src"/name;dest=snap/name
    if not dest.exists():shutil.copy2(src,dest)
    saved[name]={"path":str(dest),"sha256":hashlib.sha256(dest.read_bytes()).hexdigest()}
(HERE/"baseline_snapshot_manifest.json").write_text(json.dumps(saved,indent=2)+"\n")
rows=[]
for name in ("rdna2_attention_v3","rdna2_idol_attention_v3"):
    src=ROOT/"src"/(name+".hip");lib=ROOT/"src"/("lib"+name+".so")
    logpath=ROOT/"src"/(name+"_build.log")
    cmd=["/usr/bin/hipcc","-O3","--offload-arch=gfx1030","-shared","-fPIC","-Rpass-analysis=kernel-resource-usage",str(src),"-o",str(lib)]
    p=subprocess.run(cmd,capture_output=True,text=True);log=p.stdout+p.stderr;logpath.write_text(log)
    bad=bool(re.search(r"(?:VGPRs Spill|SGPRs Spill): [1-9]|ScratchSize \[bytes/lane\]: [1-9]|warning:",log,re.I))
    row={"name":name,"source_sha256":hashlib.sha256(src.read_bytes()).hexdigest(),
         "library_sha256":hashlib.sha256(lib.read_bytes()).hexdigest() if lib.exists() else None,
         "returncode":p.returncode,"kernels":log.count("Function Name:"),
         "gate_pass":p.returncode==0 and "Function Name:" in log and not bad,"log":str(logpath)}
    if p.returncode:row["error_tail"]=log[-3000:]
    rows.append(row);(HERE/"selected_build_results.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(json.dumps(row),flush=True)
if not all(r["gate_pass"] for r in rows):raise SystemExit(1)
