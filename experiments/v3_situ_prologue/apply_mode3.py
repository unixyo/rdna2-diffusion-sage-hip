#!/usr/bin/env python3
"""Prepare/apply the minimal measured SITU change; never copy the GEMM snapshot."""
from pathlib import Path
import argparse,difflib,hashlib,json,os,shutil
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
parser=argparse.ArgumentParser()
parser.add_argument("--apply-after-e2e",action="store_true")
args=parser.parse_args()
plan=json.loads((HERE/"staged_patch.json").read_text())
target=ROOT/plan["file"]
before=target.read_bytes()
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(before)==plan["expected_before_sha256"],"production source changed; rebase the minimal patch, never overwrite"
after=before.decode()
for change in plan["changes"]:
    assert after.count(change["before"])==1,change["name"]
    after=after.replace(change["before"],change["after"],1)
diff="".join(difflib.unified_diff(before.decode().splitlines(True),after.splitlines(True),
                              fromfile="a/"+plan["file"],tofile="b/"+plan["file"]))
(HERE/"production_mode3.patch").write_text(diff)
row={"applied":False,"file":plan["file"],"before_sha256":sha(before),
     "after_sha256":sha(after.encode()),"diff":"production_mode3.patch",
     "candidate_source_sha256":plan["candidate_source_sha256"]}
if args.apply_after_e2e:
    snapshot=HERE/"pre_adoption"
    snapshot.mkdir(exist_ok=False)
    (snapshot/"rdna2_diffusion.hip").write_bytes(before)
    library=ROOT/"src/librdna2_diffusion.so"
    if library.exists():
        shutil.copyfile(library,snapshot/library.name)
        row["pre_adoption_library_sha256"]=sha(library.read_bytes())
    temporary=target.with_suffix(".hip.situ-tmp")
    temporary.write_text(after)
    os.replace(temporary,target)
    row["applied"]=True
    (HERE/"apply_manifest.json").write_text(json.dumps(row,indent=2)+"\n")
print(json.dumps(row,indent=2))
