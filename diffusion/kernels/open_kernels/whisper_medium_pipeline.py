r"""whisper_medium_pipeline: Whisper medium's encoder (24 layers at 1024, 16 heads of 64, MLP 4096) on the NPU:
whisper_pipeline.py's plan at medium's sizes. This module runs whisper_pipeline.py once more as a module of its own with
WHISPER_VARIANT = "medium" and takes its names (acestep_xl_pipeline.py's scheme), so both sizes' plans come from one file.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("whisper_medium_pipeline_impl",
                                               Path(__file__).resolve().parent / "whisper_pipeline.py")
_impl = importlib.util.module_from_spec(_spec)
_impl.WHISPER_VARIANT = "medium"
_spec.loader.exec_module(_impl)
globals().update({k: v for k, v in vars(_impl).items() if not k.startswith("__")})

if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "--bundle":
        print(write_bundle(Path(sys.argv[2])))  # noqa: F821
        raise SystemExit(0)
    pl = plan(1536)  # noqa: F821
    print(f"{fx.plan_line(pl)}, {len(pl.ops)} ops ({len(pl.ops) - 1} a layer)")  # noqa: F821
    print(fx.streams_line(bucket_streams([1536])))  # noqa: F821
