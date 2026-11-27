import os
"""CPU-only build with a recorded warning/spill/scratch gate."""
from pathlib import Path
import hashlib,json,os,re,subprocess
root=Path(__file__).resolve().parent
compiler=os.environ.get("IDOL_FUSION_HIPCC", os.path.expanduser("~/DevSpace/rocm10-gfx1030/install/bin/hipcc"))
command=[compiler,"-O3","-std=c++17","--offload-arch=gfx1030","-shared","-fPIC",
         "-ffp-contract=off","-Werror","-Rpass-analysis=kernel-resource-usage",
         str(root/"rope.hip"),"-o",str(root/"libidol_rope.so")]
run=subprocess.run(command,capture_output=True,text=True)
(root/"build.stdout.log").write_text(run.stdout)
(root/"build.stderr.log").write_text(run.stderr)
text=run.stdout+run.stderr
summary={"kernels":len(re.findall(r"Function Name:",text)),
         "warnings":len(re.findall(r"warning:",text,re.I)),
         "vgpr_spills":len(re.findall(r"VGPRs Spill: [1-9]",text)),
         "sgpr_spills":len(re.findall(r"SGPRs Spill: [1-9]",text)),
         "scratch_gt0":len(re.findall(r"ScratchSize \[bytes/lane\]: [1-9]",text))}
summary["passed"]=run.returncode==0 and summary["kernels"]==9 and all(summary[k]==0 for k in ("warnings","vgpr_spills","sgpr_spills","scratch_gt0"))
summary["returncode"]=run.returncode
summary["command"]=command
summary["compiler_version"]=subprocess.run([compiler,"--version"],capture_output=True,text=True).stdout
summary["source_sha256"]=hashlib.sha256((root/"rope.hip").read_bytes()).hexdigest()
if run.returncode==0:summary["library_sha256"]=hashlib.sha256((root/"libidol_rope.so").read_bytes()).hexdigest()
(root/"build.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
if not summary["passed"]:raise SystemExit("experimental fusion build gate failed")
