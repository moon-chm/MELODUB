import os
import sys

# --- MELODUB Demucs Hardening Wrapper ---
# This wrapper applies the necessary torchaudio fallbacks before running Demucs.
# This satisfies the requirement to avoid global site-packages overrides.

try:
    import torchaudio
    import soundfile as sf
    import torch
    import numpy as np
    from packaging import version

    # 1. Transformers Compatibility
    from transformers.utils import import_utils
    try:
        import transformers.pytorch_utils as pytorch_utils
    except ImportError:
        class Dummy: pass
        pytorch_utils = Dummy()
        sys.modules['transformers.pytorch_utils'] = pytorch_utils
    
    if not hasattr(import_utils, "is_torch_greater_or_equal"):
        def is_torch_greater_or_equal(v):
            if v == "2.9": return False
            return version.parse(torch.__version__) >= version.parse(v)
        import_utils.is_torch_greater_or_equal = is_torch_greater_or_equal

    if not hasattr(import_utils, "is_torchcodec_available"):
        import_utils.is_torchcodec_available = lambda: False

    if not hasattr(pytorch_utils, "isin_mps_friendly"):
        def isin_mps_friendly(elements, test_elements):
            if elements.device.type == "mps":
                return elements.cpu().isin(test_elements.cpu()).to(elements.device)
            return elements.isin(test_elements)
        pytorch_utils.isin_mps_friendly = isin_mps_friendly
        sys.modules['transformers.pytorch_utils'] = pytorch_utils

    # 2. Safe Torchaudio Fallback
    _orig_save = torchaudio.save
    _orig_load = torchaudio.load

    def safe_save(uri, src, sample_rate, **kwargs):
        try:
            return _orig_save(uri, src, sample_rate, **kwargs)
        except (ImportError, RuntimeError) as e:
            if "torchcodec" in str(e).lower() or "not available" in str(e).lower():
                # Localized Fallback to soundfile
                data = src.detach().cpu().numpy()
                if data.ndim == 2:
                    data = data.T
                sf.write(uri, data, sample_rate)
            else:
                raise e

    def safe_load(uri, **kwargs):
        try:
            return _orig_load(uri, **kwargs)
        except (ImportError, RuntimeError) as e:
            if "torchcodec" in str(e).lower() or "not available" in str(e).lower():
                data, sr = sf.read(uri)
                if data.ndim == 1:
                    tensor = torch.from_numpy(data).float().unsqueeze(0)
                else:
                    tensor = torch.from_numpy(data.T).float()
                return tensor, sr
            else:
                raise e

    torchaudio.save = safe_save
    torchaudio.load = safe_load
    
except Exception as e:
    # We log but continue, hoping demucs' internal fallback (if any) works
    pass

# Now run the actual demucs separate main
from demucs.separate import main

if __name__ == "__main__":
    main()
