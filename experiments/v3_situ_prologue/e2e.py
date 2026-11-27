"""Run MOSS same-process A/B with the isolated SITU library, retaining old modes."""
import argparse
from pathlib import Path
import runpy
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from upstream_readonly import ensure_upstream_readonly
ensure_upstream_readonly()
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--situ-library", type=Path,
                    default=Path(__file__).with_name("libdiffusion_situ.so"))
opts, rest = parser.parse_known_args()
if not any(arg == "--modes" or arg.startswith("--modes=") for arg in rest):
    rest += ["--modes", "warm,base,hip_gemm_nocache,hip_gemm,hip_full,hip_full_situ,hip_full_flash_v3,hip_full_flash_v3_situ,hip_full_sage_v3,hip_full_sage_v3_situ,base"]
sys.argv = [str(ROOT / "bench/bench_moss_e2e.py"),
            "--situ-library", str(opts.situ_library.resolve()), *rest]
runpy.run_path(sys.argv[0], run_name="__main__")
