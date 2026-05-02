import os
import sys
import logging
import yaml

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from pipeline.phase4_voice import run_voice_pipeline

# Setup logging to see results
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

def load_configs():
    pipeline_config_path = os.path.join(PROJECT_ROOT, "configs", "pipeline_config.yaml")
    with open(pipeline_config_path, "r") as f:
        return yaml.safe_load(f)

def main():
    config = load_configs()
    
    # Paths for testing
    test_json = os.path.join(PROJECT_ROOT, "test_data", "translated_segments.json")
    test_output_dir = os.path.join(PROJECT_ROOT, "test_data", "output")
    os.makedirs(test_output_dir, exist_ok=True)
    
    # Create a dummy vocals file for reference (sine wave if it doesn't exist)
    dummy_vocals = os.path.join(test_output_dir, "dummy_vocals.wav")
    if not os.path.exists(dummy_vocals):
        import numpy as np
        from scipy.io import wavfile
        sample_rate = 24000
        duration = 5.0
        t = np.linspace(0, duration, int(sample_rate * duration))
        audio = 0.5 * np.sin(2 * np.pi * 440 * t)
        audio_int16 = (audio * 32767).astype(np.int16)
        wavfile.write(dummy_vocals, sample_rate, audio_int16)

    print("\n" + "="*50)
    print("STARTING ISOLATED PHASE 4 TEST")
    print("="*50 + "\n")

    final_vocals = run_voice_pipeline(
        translated_segments_path=test_json,
        vocals_path=dummy_vocals,
        output_dir=test_output_dir,
        config=config
    )

    if final_vocals and os.path.exists(final_vocals):
        print("\n" + "="*50)
        print("TEST SUCCESSFUL")
        print(f"Final audio saved to: {final_vocals}")
        print("="*50 + "\n")
    else:
        print("\n" + "="*50)
        print("TEST FAILED")
        print("="*50 + "\n")
        sys.exit(1)

if __name__ == "__main__":
    main()
