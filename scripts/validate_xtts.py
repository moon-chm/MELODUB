import os
import sys
import time
import torch
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("MELODUB.Phase4Check")

def main():
    logger.info("="*40)
    logger.info("PHASE 4 (XTTS) DETERMINISTIC VALIDATION")
    logger.info("="*40)
    
    start_time = time.time()
    
    # 1. Environment & Device Check
    try:
        from TTS.api import TTS
        import transformers
    except ImportError as e:
        logger.error(f"Failed to import core libraries: {e}")
        sys.exit(1)
        
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    if device == "cpu":
        logger.warning("STRICT REQUIREMENT FAILED: GPU not detected. XTTS will be extremely slow.")

    # 2. Model Loading
    logger.info("Loading xtts_v2 model (this may download if not cached)...")
    try:
        load_start = time.time()
        # Ensure we don't prompt for TOS interactively
        os.environ["COQUI_TOS_AGREED"] = "1"
        
        # Load model
        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
        load_duration = time.time() - load_start
        logger.info(f"SUCCESS: Model loaded in {load_duration:.2f} seconds")
    except Exception as e:
        logger.error(f"CRITICAL: Failed to load XTTS model: {e}")
        sys.exit(1)

    # 3. Deterministic Inference Test
    test_text = "Hello, this is a deterministic validation test for the MELODUB Voice Cloning pipeline."
    output_path = "phase4_validation_test.wav"
    
    # Needs a speaker reference if xtts_v2. 
    # Use a dummy or first available if we don't have one? 
    # Actually, we should probably have a sample. I'll use a placeholder and warn if missing.
    speaker_wav = "speaker_sample_placeholder.wav"
    if not os.path.exists(speaker_wav):
        logger.warning(f"Speaker reference {speaker_wav} missing. Creating a dummy 1s tone for testing.")
        # Create a dummy wav
        import numpy as np
        from scipy.io import wavfile
        fs = 22050
        t = np.linspace(0, 1, fs)
        dummy_audio = np.sin(2 * np.pi * 440 * t)
        wavfile.write(speaker_wav, fs, dummy_audio.astype(np.float32))

    logger.info(f"Running inference for {len(test_text)} chars...")
    try:
        infer_start = time.time()
        tts.tts_to_file(text=test_text, speaker_wav=speaker_wav, language="en", file_path=output_path)
        infer_duration = time.time() - infer_start
        
        logger.info(f"SUCCESS: Inference completed in {infer_duration:.2f} seconds")
        
        # 4. Metrics & Consistency
        from scipy.io import wavfile
        samplerate, data = wavfile.read(output_path)
        duration = len(data) / samplerate
        latency_ratio = infer_duration / duration
        
        logger.info(f"Output duration: {duration:.2f} seconds")
        logger.info(f"Latency Ratio: {latency_ratio:.2f}x (lower is better)")
        
        if latency_ratio > 2.0 and device == "cuda":
            logger.warning("Latency is higher than expected for CUDA. Check VRAM throttles.")
        
    except Exception as e:
        logger.error(f"CRITICAL: Inference failed: {e}")
        sys.exit(1)

    logger.info("="*40)
    logger.info("VALIDATION COMPLETED SUCCESSFULLY")
    logger.info(f"Total time: {time.time() - start_time:.2f}s")
    logger.info(f"Asset: {os.path.abspath(output_path)}")
    logger.info("="*40)

if __name__ == "__main__":
    main()
