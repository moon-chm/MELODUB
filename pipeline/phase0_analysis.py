import librosa
import numpy as np
import logging
import os
from utils.validation_utils import save_json

logger = logging.getLogger("MELODUB.pipeline.analysis")

def analyze_audio(audio_path, output_dir):
    """
    Phase 0: Audio Pre-Analysis
    Extracts BPM, Key, Energy Curve, and Sections.
    """
    logger.info(f"Starting Phase 0: Audio Analysis for {audio_path}")
    
    try:
        y, sr = librosa.load(audio_path, sr=None)
        
        # 1. BPM and Confidence
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
        # librosa 0.10+ returns tempo as array/float
        bpm = float(tempo[0]) if isinstance(tempo, (np.ndarray, list)) else float(tempo)
        
        # 2. Key Detection (Chroma features)
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
        key_idx = np.argmax(np.mean(chroma, axis=1))
        keys = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        key = keys[key_idx]
        
        # 3. Energy Curve (RMS)
        rms = librosa.feature.rms(y=y)[0]
        energy_curve = rms.tolist()
        
        # 4. Sections (Basic structural segmentation)
        # Using onset strength for simple segmentation
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        # Detect large changes in onset strength as potential section boundaries
        # This is a fallback; advanced structural analysis usually uses self-similarity matrices
        # For now, we'll provide timestamps of potential "beats" as a reference
        beat_times = librosa.frames_to_time(beats, sr=sr).tolist()
        
        analysis_data = {
            "bpm": round(bpm, 2),
            "bpm_confidence": 0.8, # Placeholder until better estimator implemented
            "key": key,
            "duration": float(librosa.get_duration(y=y, sr=sr)),
            "beat_times": beat_times[:10], # Just a sample for now
            "energy_curve_sample": energy_curve[::100], # Downsampled for JSON size
            "status": "success"
        }
        
        output_path = os.path.join(output_dir, "analysis.json")
        save_json(analysis_data, output_path)
        
        logger.info(f"Phase 0 completed. Key: {key}, BPM: {bpm}")
        return analysis_data
        
    except Exception as e:
        logger.error(f"Phase 0 failed: {e}")
        # Fallback as per Strategy
        fallback_data = {
            "bpm": 120.0,
            "key": "C",
            "status": "fallback",
            "error": str(e)
        }
        save_json(fallback_data, os.path.join(output_dir, "analysis.json"))
        return fallback_data
