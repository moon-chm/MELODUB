import os
import logging
import json
import librosa
import numpy as np
from utils.audio_utils import load_audio, save_audio, apply_time_stretch, apply_fades, overlay_with_crossfade

logger = logging.getLogger("MELODUB.pipeline.alignment")

def stretch_and_align_chunk(chunk_audio, sr, meta, canvas):
    """
    Applies hierarchical time-stretching to a chunk and places it on the canvas.
    """
    orig_start = meta['orig_start']
    orig_end = meta['orig_end']
    target_dur = orig_end - orig_start
    actual_dur = len(chunk_audio) / sr
    
    # 1. Tolerance Check (±50ms)
    diff = abs(target_dur - actual_dur)
    if diff < 0.050:
        logger.info(f"Chunk {meta['chunk_id']} within tolerance ({diff:.3f}s). Skipping stretch.")
        placed_audio = chunk_audio
    else:
        # 2. Ratio Calculation & Guardrails (0.9 - 1.1)
        ratio = target_dur / actual_dur
        applied_ratio = np.clip(ratio, 0.9, 1.1)
        
        if abs(ratio - applied_ratio) > 0.001:
            logger.warning(f"Chunk {meta['chunk_id']} stretch {ratio:.2f} exceeds limits. Clamping to {applied_ratio:.2f}")
        
        # 3. Apply Stretch
        stretch_rate = 1.0 / applied_ratio
        logger.info(f"Stretching Chunk {meta['chunk_id']} | Ratio: {applied_ratio:.2f} | Target: {target_dur:.2f}s")
        try:
            placed_audio = apply_time_stretch(chunk_audio, sr, stretch_rate)
        except Exception as e:
            logger.warning(f"Memory error during stretch for Chunk {meta['chunk_id']}. Bypassing stretch: {e}")
            placed_audio = chunk_audio
    
    # 4. Final Polish & Placement
    placed_audio = apply_fades(placed_audio, sr, fade_ms=10)
    start_sample = int(orig_start * sr)
    
    return overlay_with_crossfade(canvas, placed_audio, start_sample)

def run_alignment_pipeline(synthesized_vocals_path, translated_json_path, instrumental_path, output_dir):
    """
    Phase 5: Audio Alignment and Time-Stretching.
    """
    logger.info(f"Starting Phase 5: Alignment for {synthesized_vocals_path}")
    
    # 1. Load Data
    try:
        synth_data = load_audio(synthesized_vocals_path)
        if synth_data is None or synth_data[0] is None:
            logger.error("Synthesized vocals audio missing or empty.")
            return None
        y_synth, sr = synth_data
        
        inst_data = load_audio(instrumental_path)
        if inst_data is None or inst_data[0] is None:
            logger.error("Instrumental audio missing or empty.")
            return None
        y_inst, _ = inst_data
        
        # Load Synthesis Map
        map_path = os.path.join(os.path.dirname(synthesized_vocals_path), "synthesis_map.json")
        if not os.path.exists(map_path):
            logger.error(f"Synthesis map missing: {map_path}. Cannot align.")
            return None
            
        with open(map_path, 'r', encoding='utf-8') as f:
            synthesis_map = json.load(f)
            
    except Exception as e:
        logger.error(f"Failed to load alignment inputs: {e}")
        return None

    # 2. Setup Canvas
    canvas = np.zeros_like(y_inst)
    
    # 3. Hierarchical Alignment Loop
    for chunk_meta in synthesis_map['chunks']:
        try:
            # Slice audio from the continuous stream
            start_idx = chunk_meta['sample_start']
            end_idx = chunk_meta['sample_end']
            
            # Guard against index errors
            if end_idx > len(y_synth):
                logger.warning(f"Chunk {chunk_meta['chunk_id']} range exceeds audio length. Truncating.")
                end_idx = len(y_synth)
                
            chunk_audio = y_synth[start_idx:end_idx]
            
            if len(chunk_audio) == 0:
                logger.warning(f"Chunk {chunk_meta['chunk_id']} has zero samples. Skipping.")
                continue
            
            # Level 1 Alignment
            canvas = stretch_and_align_chunk(chunk_audio, sr, chunk_meta, canvas)
            
        except Exception as e:
            logger.error(f"Failed to align chunk {chunk_meta.get('chunk_id')}: {e}")

    # 5. Save Output
    output_path = os.path.join(output_dir, "aligned_vocals.wav")
    save_audio(canvas, output_path, sr)
    
    logger.info(f"Phase 5 completed. Aligned vocals saved to {output_path}")
    return output_path

if __name__ == "__main__":
    import argparse
    import logging
    
    parser = argparse.ArgumentParser(description="Phase 5: Audio Alignment")
    parser.add_argument("synthesized_vocals_wav", help="Path to synthesized vocals")
    parser.add_argument("translated_json", help="Path to translated segments JSON")
    parser.add_argument("instrumental_wav", help="Path to instrumental wav")
    parser.add_argument("output_dir", help="Output directory")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    run_alignment_pipeline(
        args.synthesized_vocals_wav,
        args.translated_json,
        args.instrumental_wav,
        args.output_dir
    )
