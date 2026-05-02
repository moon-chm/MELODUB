import os
import argparse
import yaml
import logging
import sys
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("MELODUB")

def apply_essential_patches():
    """Applies only the bare minimum patches needed for the environment to run."""
    try:
        import torch
        import torchaudio
        import soundfile as sf
        from types import ModuleType

        # 1. Torchaudio Bypasses (Essential for Torch 2.11+)
        def safe_load(uri, **kwargs):
            data, sr = sf.read(uri)
            if data.ndim == 1: tensor = torch.from_numpy(data).float().unsqueeze(0)
            else: tensor = torch.from_numpy(data.T).float()
            return tensor, sr
        def safe_save(uri, src, sample_rate, **kwargs):
            data = src.detach().cpu().numpy()
            if data.ndim == 2: data = data.T
            sf.write(uri, data, sample_rate)
        def safe_info(uri, **kwargs):
            data, sr = sf.read(uri)
            class MockInfo:
                def __init__(self, d, s):
                    self.sample_rate = s
                    self.num_frames = len(d); self.num_channels = d.shape[1] if d.ndim > 1 else 1
            return MockInfo(data, sr)
        
        torchaudio.load = safe_load
        torchaudio.save = safe_save
        torchaudio.info = safe_info
        if hasattr(torchaudio, "load_with_torchcodec"): torchaudio.load_with_torchcodec = safe_load

        # 2. Transformers Namespace Injections (Essential for Coqui-TTS imports)
        import transformers
        if not hasattr(transformers, "utils"):
            transformers.utils = ModuleType("transformers.utils")
            sys.modules["transformers.utils"] = transformers.utils
        
        try:
            import transformers.utils.import_utils as imp
        except ImportError:
            imp = ModuleType("transformers.utils.import_utils")
            sys.modules["transformers.utils.import_utils"] = imp
            transformers.utils.import_utils = imp
            
        def patched_is_torch_greater_or_equal(v):
            if str(v) == "2.9": return False # Skip torchcodec check
            return True
        imp.is_torch_greater_or_equal = patched_is_torch_greater_or_equal
        imp.is_torchcodec_available = lambda: False

        try:
            import transformers.pytorch_utils as pu
        except ImportError:
            pu = ModuleType("transformers.pytorch_utils")
            sys.modules["transformers.pytorch_utils"] = pu
        if not hasattr(pu, "isin_mps_friendly"):
            def patched_isin(elements, test_elements):
                if hasattr(elements, "isin"):
                    return elements.isin(test_elements)
                import torch
                if not isinstance(test_elements, torch.Tensor):
                    test_elements = torch.tensor(test_elements, device=elements.device)
                return (elements[..., None] == test_elements).any(-1)
            pu.isin_mps_friendly = patched_isin
            if "transformers.pytorch_utils" in sys.modules:
                setattr(sys.modules["transformers.pytorch_utils"], "isin_mps_friendly", patched_isin)

        # 3. Patch scipy for librosa compatibility if needed
        import scipy.signal
        if not hasattr(scipy.signal, 'hann'):
            import scipy.signal.windows
            scipy.signal.hann = scipy.signal.windows.hann

        logger.info("Essential patches applied.")
    except Exception as e:
        logger.error(f"Failed essential patches: {e}")

# Apply patches
apply_essential_patches()

def load_config(config_path="configs/pipeline_config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def run_pipeline(input_file, output_dir=None, phase1_only=False, skip_phase1=False, skip_phase2=False, skip_phase3=False, skip_phase4=False, skip_phase5=False):
    from pipeline.phase0_analysis import analyze_audio
    from pipeline.phase1_separation import separate_layers
    from pipeline.phase2_transcription import run_transcription_pipeline
    from pipeline.phase3_translation import translate_lyrics
    from pipeline.phase4_voice import run_voice_pipeline
    from pipeline.phase5_alignment import run_alignment_pipeline
    from pipeline.phase6_mix_master import run_mix_master_pipeline

    config = load_config()
    if not output_dir:
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(config['paths']['output_dir'], f"{base_name}_{timestamp}")
    
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"MELODUB Running: {input_file} -> {output_dir}")

    vocals_wav = os.path.join(output_dir, "vocals.wav")
    instrumentals_wav = os.path.join(output_dir, "instrumentals.wav")
    analysis_json = os.path.join(output_dir, "analysis.json")
    transcript_json = os.path.join(output_dir, "transcript_enriched.json")
    translated_json = os.path.join(output_dir, "translated_segments.json")
    synthetic_vocals_wav = os.path.join(output_dir, "raw_synthesized_vocals.wav")

    if not skip_phase1:
        if not analyze_audio(input_file, output_dir): return
        if not separate_layers(input_file, output_dir, config.get('models', {}).get('demucs', {}).get('name', 'htdemucs_ft')): return
    
    if phase1_only: return True
    if not skip_phase2: run_transcription_pipeline(vocals_wav, output_dir, analysis_json, config)
    if not skip_phase3: translate_lyrics(transcript_json, analysis_json, output_dir, config)
    if not skip_phase4:
        if not run_voice_pipeline(translated_json, vocals_wav, output_dir, config): return
    if not skip_phase5:
        run_alignment_pipeline(synthetic_vocals_wav, translated_json, instrumentals_wav, output_dir)
    final = run_mix_master_pipeline(instrumentals_wav, os.path.join(output_dir, "aligned_vocals.wav"), output_dir)
    if final: logger.info(f"SUCCESS: {final}")
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MELODUB - AI Music Translation Pipeline")
    parser.add_argument("input", help="Input file")
    parser.add_argument("--output-dir", help="Output dir", default=None)
    parser.add_argument("--phase1-only", action="store_true")
    parser.add_argument("--skip-phase1", action="store_true")
    parser.add_argument("--skip-phase2", action="store_true")
    parser.add_argument("--skip-phase3", action="store_true")
    parser.add_argument("--skip-phase4", action="store_true")
    parser.add_argument("--skip-phase5", action="store_true")
    args = parser.parse_args()

    try:
        run_pipeline(args.input, args.output_dir, phase1_only=args.phase1_only, skip_phase1=args.skip_phase1, skip_phase2=args.skip_phase2, skip_phase3=args.skip_phase3, skip_phase4=args.skip_phase4, skip_phase5=args.skip_phase5)
    except Exception as e:
        logger.critical(f"Crashed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)
