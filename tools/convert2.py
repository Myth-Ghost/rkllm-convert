import argparse
import resource
import time

from rkllm.api import RKLLM

ap = argparse.ArgumentParser()
ap.add_argument("--path", required=True)
ap.add_argument("--dataset", required=True)
ap.add_argument("--dtype", default="w4a8")
ap.add_argument("--algo", default="normal")
ap.add_argument("--hybrid", type=float, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

t0 = time.time()
note = lambda what: print(f"[{(time.time() - t0) / 60:.1f} min] {what}, peak GB:", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, flush=True)
llm = RKLLM()
assert llm.load_huggingface(model=a.path, device="cpu", dtype="bfloat16") == 0, "load failed"
note("loaded")
assert llm.build(do_quantization=True, optimization_level=1, quantized_dtype=a.dtype, quantized_algorithm=a.algo,
                 num_npu_core=3, extra_qparams=None, dataset=a.dataset, hybrid_rate=a.hybrid, calib_batch_size=2,
                 target_platform="rk3588") == 0, "build failed"
note("built")
assert llm.export_rkllm(a.out) == 0, "export failed"
note("done")
