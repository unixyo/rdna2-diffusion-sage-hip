#!/usr/bin/env python3
"""Reproducible scale/sentinel patch. Root invokes only after the GPU queue ends."""
from __future__ import annotations
import argparse,ast,datetime,hashlib,json,shutil
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def digest(content):return hashlib.sha256(content.encode()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--apply-after-queue",action="store_true",
                   help="Root has confirmed no queued process needs the current source manifest")
    args=p.parse_args()
    plan_path=HERE/"patch_plan.json";plan=json.loads(plan_path.read_text())
    checked=[]
    for item in plan["source_changes"]:
        path=ROOT/item["path"]
        if not path.resolve().is_relative_to(ROOT):raise RuntimeError("Path escaped repository")
        current=sha(path) if path.exists() else None
        new=digest(item["content"])
        if current not in (item["expected_sha256"],new):
            raise RuntimeError("Unexpected source change: "+str(path))
        if path.suffix==".py":ast.parse(item["content"],filename=str(path))
        checked.append({**item,"before":current,"after":new})
    summary=[{k:x[k] for k in ("path","before","after")} for x in checked]
    if not args.apply_after_queue:
        print(json.dumps({"applied":False,"plan_sha256":sha(plan_path),"changes":summary},indent=2))
        return
    if all(x["before"]==x["after"] for x in checked):
        print(json.dumps({"applied":False,"already_applied":True,"changes":summary},indent=2))
        return
    snapshot=HERE/"prepatch";snapshot.mkdir(exist_ok=True)
    records=[]
    paths={x["path"] for x in checked if x["expected_sha256"] is not None}
    paths.update(plan["prepatch_libraries"])
    # Preserve the ABI metadata and built C++ modules as well as the raw HIP libraries.
    for path in (ROOT/"src/_cpp_cache").rglob("*"):
        if path.is_file() and (path.name=="manifest.json" or path.suffix==".so"):
            paths.add(str(path.relative_to(ROOT)))
    for relative in sorted(paths):
        src=ROOT/relative;dst=snapshot/relative
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():shutil.copy2(src,dst)
        records.append({"path":relative,"snapshot":str(dst.relative_to(ROOT)),
                        "sha256":sha(dst),"bytes":dst.stat().st_size})
    for item in checked:
        if item["before"]==item["after"]:continue
        path=ROOT/item["path"];path.parent.mkdir(parents=True,exist_ok=True)
        temp=path.with_name(path.name+".scale_patch_pending")
        temp.write_text(item["content"])
        temp.replace(path)
    applied={"applied":True,"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
             "plan_sha256":sha(plan_path),"max_abs_scale":plan["max_abs_scale"],
             "changes":summary,"prepatch_snapshot":records,
             "next":"Whole build for every runtime ABI, full production guards, strict prepatch parity, representative E2E."}
    (HERE/"apply_manifest.json").write_text(json.dumps(applied,indent=2)+"\n")
    print(json.dumps({"applied":True,"manifest":str(HERE/"apply_manifest.json"),"changes":summary},indent=2))

if __name__=="__main__":main()
