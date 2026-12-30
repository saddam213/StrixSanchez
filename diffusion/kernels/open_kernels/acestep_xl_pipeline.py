r"""acestep_xl_pipeline: ACE-Step 1.5 XL turbo (ACE-Music/acestep-v15-xl-turbo; diffusers' AceStepTransformer1DModel with
hidden 2560, 32 query heads, MLP 9728, 32 blocks) on the NPU: acestep_pipeline.py's plan at XL's sizes. This module runs
acestep_pipeline.py once more as a module of its own with ACESTEP_VARIANT = "xl" and takes its names, so both models'
plans come from one file (the hidden rows padded to a stride of 3072 and the MLP to 10240 for dit_gemm, zeros there).
The condition encoder is the turbo's at the same width (2048; 8 of its tensors differ) and so is the audio VAE.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("acestep_xl_pipeline_impl",
                                               Path(__file__).resolve().parent / "acestep_pipeline.py")
_impl = importlib.util.module_from_spec(_spec)
_impl.ACESTEP_VARIANT = "xl"
_spec.loader.exec_module(_impl)
globals().update({k: v for k, v in vars(_impl).items() if not k.startswith("__")})
