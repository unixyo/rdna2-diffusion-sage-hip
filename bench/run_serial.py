"""Run a recorded GPU benchmark queue strictly one subprocess at a time."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import time

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--plan",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    root=Path(__file__).resolve().parents[1]
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=True)
    plan=json.loads(args.plan.read_text())
    result={"serial":True,"plan":plan,"jobs":[]}
    for i,job in enumerate(plan):
        prefix=args.out/f"{i:02d}_{job['name']}"
        env=os.environ.copy()
        env.update(PYTHONDONTWRITEBYTECODE="1",
                   MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1="0",
                   MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53="0")
        env.update(job.get("env",{}))
        started=time.time();t0=time.perf_counter()
        print("SERIAL_START",job["name"],flush=True)
        with prefix.with_suffix(".stdout.txt").open("wb") as stdout, prefix.with_suffix(".stderr.txt").open("wb") as stderr:
            process=subprocess.run(job["argv"],cwd=root,env=env,stdout=stdout,stderr=stderr,check=False)
        row={"name":job["name"],"argv":job["argv"],"started_unix":started,
             "wall_s":time.perf_counter()-t0,"exit_code":process.returncode,
             "stdout":str(prefix.with_suffix(".stdout.txt")),
             "stderr":str(prefix.with_suffix(".stderr.txt"))}
        result["jobs"].append(row)
        (args.out/"jobs.json").write_text(json.dumps(result,indent=2)+"\n")
        print("SERIAL_DONE",json.dumps(row),flush=True)
        if process.returncode:
            raise SystemExit(process.returncode)
    result["passed"]=True
    (args.out/"jobs.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":
    main()
