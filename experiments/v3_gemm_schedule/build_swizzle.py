#!/usr/bin/env python3
"""CPU-only build of generated LDS-swizzle variants; all failed attempts retained."""
import hashlib,json,os,re,subprocess,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
os.environ["HIP_VISIBLE_DEVICES"]="-1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.nice(10)
cores=os.sched_getaffinity(0).intersection({12,13,14,15})
if cores:os.sched_setaffinity(0,cores)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
result={"gpu_execution":False,"hypothesis":"XOR rows replace LDS padding: BK64 33792 to 32768B, retain aligned int4 reads and exact arithmetic","variants":[]}
for name in ("swizzle","swizzle_unroll2","swizzle_unroll4"):
    source=HERE/(name+".hip");lib=HERE/("libdiffusion_"+name+".so")
    cmd=["hipcc","-O3","--offload-arch=gfx1030","-shared","-fPIC","-Rpass-analysis=kernel-resource-usage",str(source),"-o",str(lib)]
    t=time.perf_counter();p=subprocess.run(cmd,capture_output=True)
    (HERE/(name+".stdout.log")).write_bytes(p.stdout)
    (HERE/(name+".stderr.log")).write_bytes(p.stderr)
    diag=(p.stdout+p.stderr).decode(errors="replace")
    row={"name":name,"command":cmd,"exit_code":p.returncode,"wall_s":time.perf_counter()-t,"source_sha256":sha(source),
         "kernel_count":diag.count("Function Name:"),"vgpr_spill_count":len(re.findall(r"VGPRs Spill: [1-9]",diag)),
         "sgpr_spill_count":len(re.findall(r"SGPRs Spill: [1-9]",diag)),
         "scratch_nonzero_count":len(re.findall(re.escape("ScratchSize [bytes/lane]: ")+"[1-9]",diag)),
         "warning_count":len(re.findall("warning:",diag,re.I)),"library":str(lib),"source":str(source)}
    row["pass"]=row["exit_code"]==0 and row["kernel_count"]>0 and not any(row[k] for k in ("vgpr_spill_count","sgpr_spill_count","scratch_nonzero_count","warning_count"))
    if lib.is_file():row["library_sha256"]=sha(lib)
    result["variants"].append(row)
    (HERE/"swizzle_build_results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(row),flush=True)
