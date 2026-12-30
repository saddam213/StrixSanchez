r"""stableaudio_medium_pipeline: Stable Audio 3 Medium (24 blocks at 1536, 24 heads of 64, differential attention in
both attentions) on the NPU: stableaudio_pipeline.py's plan at Medium's sizes. This module runs stableaudio_pipeline.py
once more as a module of its own with SA3_VARIANT = "medium" and takes its names (whisper_medium_pipeline.py's scheme),
so both models' plans come from one file. See stableaudio_pipeline.py (DIFF) for the differential attention.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("stableaudio_medium_pipeline_impl",
                                               Path(__file__).resolve().parent / "stableaudio_pipeline.py")
_impl = importlib.util.module_from_spec(_spec)
_impl.SA3_VARIANT = "medium"
_spec.loader.exec_module(_impl)
globals().update({k: v for k, v in vars(_impl).items() if not k.startswith("__")})

if __name__ == "__main__":
    import sys

    for M in [int(a) for a in sys.argv[1:]] or list(DEFAULT_BUCKETS):  # noqa: F821
        pl = plan(tokens=M)  # noqa: F821
        print(f"{fx.plan_line(pl)}, {pl.meta['step_ops']} per step, {fx.switches(pl.ops)} kernel-set switches")  # noqa: F821
        print(fx.streams_line(bucket_streams([M])))  # noqa: F821
