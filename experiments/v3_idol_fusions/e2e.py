"""Run the unchanged official E2E harness with process-local experimental RoPE."""
import argparse,hashlib,json,os,runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"bench"))
from upstream_readonly import ensure_upstream_readonly
ensure_upstream_readonly()
ap=argparse.ArgumentParser(add_help=False)
ap.add_argument("--arithmetic",type=int,choices=range(9),required=True)
opts,rest=ap.parse_known_args()
if "--out" not in rest:
    raise SystemExit("--out is required by the official harness")
out=Path(rest[rest.index("--out")+1]).resolve()
out.mkdir(parents=True,exist_ok=True)
LAB=Path.home() / "DevSpace/idol-rdna2-lab01"
sys.path[:0]=[str(LAB),str(LAB/"upstream"),str(LAB/"scripts")]
os.environ.setdefault("ATTN_BACKEND","sage_rdna2")
from fused_rope import install
source=Path(__file__).with_name("rope.hip")
library=Path(__file__).with_name("libidol_rope.so")
meta={"arithmetic":opts.arithmetic,"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
      "library_sha256":hashlib.sha256(library.read_bytes()).hexdigest(),
      "production_modified":False,"acceptance":"Requires a previously passing bitwise micro/full-model gate and this actual 50-step E2E result."}
with install(opts.arithmetic) as hits:
    try:
        sys.argv=[str(ROOT/"bench/bench_idol_50step_ab.py"),*rest]
        runpy.run_path(sys.argv[0],run_name="__main__")
    finally:
        meta["hits"]=dict(hits)
        (out/"rope_fusion.json").write_text(json.dumps(meta,indent=2)+"\n")
