import os
import logging
import numpy as np
from utils.audio_utils import load_audio, save_audio, apply_vocal_chain, master_to_mp3

logger = logging.getLogger("MELODUB.pipeline.mix_master")

def run_mix_master_pipeline(instrumental_path, aligned_vocals_path, output_dir):
    """
    Phase 6: Final Mixing and Mastering.
    """
    logger.info(f"Starting Phase 6: Mixing & Mastering")
    
    # 1. Load Stems
    try:
        y_inst, sr = load_audio(instrumental_path)
        y_vocals, _ = load_audio(aligned_vocals_path)
    except Exception as e:
        logger.error(f"Failed to load stems for mixing: {e}")
        return None

    # 2. Vocal Processing Chain (Pedalboard)
    logger.info("Applying vocal bus processing...")
    # Defaulting to Small Studio parameters from Phase 6 design
    y_vocals_processed = apply_vocal_chain(y_vocals, sr, room_size=0.15, wet_level=0.1)
    
    # 3. Mixing
    logger.info("Combining stems (Inst: 1.0, Voc: 0.85)...")
    target_len = max(len(y_inst), len(y_vocals_processed))
    mix = np.zeros((target_len, 2))
    
    # Add Instrumental (Gain 1.0)
    mix[:len(y_inst)] += y_inst * 1.0
    
    # Add Vocals (Gain 0.85) - Standard balance for lead vocals
    mix[:len(y_vocals_processed)] += y_vocals_processed * 0.85
    
    # 4. Perceptual Gain Stage (Hybrid RMS + Peak)
    def get_stats(audio):
        peak = 20 * np.log10(np.max(np.abs(audio)) + 1e-9)
        rms = 20 * np.log10(np.sqrt(np.mean(audio**2)) + 1e-9)
        return peak, rms

    mix_peak, mix_rms = get_stats(mix)
    logger.info(f"[Pre-Master] Mix Stats | Peak: {mix_peak:.2f} dBFS | RMS: {mix_rms:.2f} dBFS")
    
    # Target: Avoid pre-master clipping
    target_peak_db = -1.0
    if mix_peak > target_peak_db:
        attenuation_db = mix_peak - target_peak_db
        logger.info(f"Mix exceeds ceiling. Attenuating by {attenuation_db:.2f} dB for clean headroom.")
        mix *= 10**(-attenuation_db / 20.0)

    # 5. Short-Term Consistency Check (Soft ±2/±3 LU Target)
    # Check 3s windows to identify excessive swings
    window_samples = int(3.0 * sr)
    if len(mix) > window_samples:
        vocal_rms_windows = []
        for i in range(0, len(y_vocals_processed), window_samples):
            window = y_vocals_processed[i:i+window_samples]
            if len(window) < window_samples // 2: continue
            vocal_rms_windows.append(20 * np.log10(np.sqrt(np.mean(window**2)) + 1e-9))
        
        if vocal_rms_windows:
            avg_v_rms = np.mean(vocal_rms_windows)
            max_swing = np.max(vocal_rms_windows) - np.min(vocal_rms_windows)
            logger.info(f"[Loudness] Vocal Perceptual Swings: {max_swing:.2f} LU")
            if max_swing > 5.0:  # If swing is > 5 LU, warn (soft target is 2-3)
                logger.warning(f"High dynamic swing detected ({max_swing:.2f} LU). Consider compression adjustment.")

    # Save temporary mixed wav for FFmpeg pass
    mix_wav_path = os.path.join(output_dir, "temp_mix_premaster.wav")
    save_audio(mix, mix_wav_path, sr)
    
    # 5. Mastering (FFmpeg 2-pass Loudnorm)
    logger.info("Applying 2-pass mastering and MP3 export...")
    final_output_path = os.path.join(output_dir, "final_output.mp3")
    
    success = master_to_mp3(
        mix_wav_path, 
        final_output_path, 
        target_lufs=-14, 
        target_peak=-1.5
    )
    
    if success:
        # Cleanup temp file
        if os.path.exists(mix_wav_path):
            os.remove(mix_wav_path)
        logger.info(f"Phase 6 completed. Final output saved to {final_output_path}")
        return final_output_path
    else:
        logger.error("Mastering failed.")
        return None
