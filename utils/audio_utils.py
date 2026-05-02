import soundfile as sf
import numpy as np
import os
import logging

import pydub
from pydub import AudioSegment
from pydub.effects import normalize, strip_silence

logger = logging.getLogger("MELODUB.utils.audio")

def load_audio(file_path, target_sr=44100):
    """Loads audio file and returns data and sample rate."""
    try:
        data, sr = sf.read(file_path)
        # Ensure it's stereo
        if len(data.shape) == 1:
            data = np.stack([data, data], axis=-1)
            
        # 1.1 Resample if sr != target_sr
        if sr != target_sr:
            import librosa
            logger.info(f"Resampling {file_path} from {sr} to {target_sr}")
            # librosa expects (channels, samples) for resample usually, 
            # or mono. We transpose for (samples, channels).
            data = librosa.resample(data.T, orig_sr=sr, target_sr=target_sr).T
            sr = target_sr
            
        return data, sr
    except Exception as e:
        logger.error(f"Error loading audio {file_path}: {e}")
        return None, None

def save_audio(data, file_path, sr=44100, subtype='FLOAT'):
    """Saves audio data to wav file."""
    try:
        sf.write(file_path, data, sr, subtype=subtype)
        logger.info(f"Saved audio to {file_path}")
    except Exception as e:
        logger.error(f"Error saving audio {file_path}: {e}")

def combine_stems(stem_paths, output_path, sr=44100):
    """Combines multiple stems into a single audio file."""
    combined = None
    
    for path in stem_paths:
        if not os.path.exists(path):
            logger.warning(f"Stem path not found: {path}")
            continue
            
        data, _ = load_audio(path, sr)
        if data is not None:
            if combined is None:
                combined = data
            else:
                # Ensure same length or pad
                min_len = min(len(combined), len(data))
                if len(combined) != len(data):
                    logger.debug(f"Stem length mismatch. Clipping/Padding...")
                    # For now just clip to shortest to be safe, or pad with zeros
                    target_len = max(len(combined), len(data))
                    new_combined = np.zeros((target_len, 2))
                    new_combined[:len(combined)] += combined
                    new_combined[:len(data)] += data
                    combined = new_combined
                else:
                    combined += data
                    
    if combined is not None:
        save_audio(combined, output_path, sr)
        return output_path
    return None

def apply_time_stretch(y, sr, ratio):
    """
    Applies pitch-preserving time-stretching.
    Uses pyrubberband if available, else falls back to librosa.
    """
    try:
        import pyrubberband as pyrb
        from librosa import resample
        # pyrubberband usually works on mono or stereo
        return pyrb.time_stretch(y, sr, ratio)
    except ImportError:
        import librosa
        # librosa expects rate > 0
        return librosa.effects.time_stretch(y, rate=ratio)

def apply_fades(y, sr, fade_ms=5):
    """Applies short linear fade-in and fade-out."""
    fade_samples = int(fade_ms * sr / 1000)
    if len(y) < fade_samples * 2:
        return y
    
    fade_in = np.linspace(0, 1, fade_samples).reshape(-1, 1)
    fade_out = np.linspace(1, 0, fade_samples).reshape(-1, 1)
    
    # Broadcast to stereo if needed
    if y.ndim > 1:
        y[:fade_samples] *= fade_in
        y[-fade_samples:] *= fade_out
    else:
        y[:fade_samples] *= fade_in[:, 0]
        y[-fade_samples:] *= fade_out[:, 0]
    return y

def overlay_with_crossfade(canvas, segment, position_samples, crossfade_samples=441):
    """
    Overlays a segment onto a canvas with a crossfade if it overlaps existing audio.
    """
    end_pos = position_samples + len(segment)
    
    # Ensure canvas is long enough
    if end_pos > len(canvas):
        # canvas is (samples, channels)
        padding = np.zeros((end_pos - len(canvas), canvas.shape[1]))
        canvas = np.concatenate([canvas, padding])
        
    # Simple addition for now, real crossfade would require knowing previous segment's tail
    # But since we're using fades on each segment, simple addition is often enough
    # as the fades create the crossfade region.
    canvas[position_samples:end_pos] += segment
    return canvas

def apply_vocal_chain(y, sr, room_size=0.15, wet_level=0.1):
    """
    Applies the vocal processing chain using Spotify's Pedalboard.
    Chain: EQ -> Compression -> Presence -> Limiter (Safety)
    """
    try:
        from pedalboard import Pedalboard, HighpassFilter, Compressor, Reverb, PeakFilter, HighShelfFilter, Gain, Limiter
        
        # Guardrail: Assert not clipped at input
        input_peak = np.max(np.abs(y))
        if input_peak > 1.0:
            logger.warning(f"Vocal chain input clipped ({20*np.log10(input_peak):.2f} dBFS). Normalizing.")
            y = y / (input_peak + 1e-6)

        # 0. Center Lead Vocal (Mono Summing)
        # We sum L+R and divide by sqrt(2) to preserve panning law power, 
        # or simply repeat to keep it mono-centered in a stereo container.
        if y.shape[1] > 1:
            y_mono = np.mean(y, axis=1, keepdims=True)
            y = np.repeat(y_mono, 2, axis=1)

        # Define the chain
        board = Pedalboard([
            # 1. High-pass filter (Raised to 100 Hz, gentle slope)
            HighpassFilter(cutoff_frequency_hz=100.0),
            
            # 2. EQ Refinement
            # Mud cut
            PeakFilter(cutoff_frequency_hz=300.0, gain_db=-3.0, q=1.0),
            # Harshness dip (2.5kHz)
            PeakFilter(cutoff_frequency_hz=2500.0, gain_db=-1.5, q=1.5),
            # De-esser (Static gentle dip 6-8kHz)
            PeakFilter(cutoff_frequency_hz=7000.0, gain_db=-1.5, q=2.0),
            # Presence boost (targeted)
            PeakFilter(cutoff_frequency_hz=4000.0, gain_db=2.0, q=1.0),
            # Air boost (gentle shelf)
            HighShelfFilter(cutoff_frequency_hz=9000.0, gain_db=1.5),
            
            # 3. Punchy Compression (Controlled)
            Compressor(
                threshold_db=-20.0, 
                ratio=3.0, 
                attack_ms=20.0, 
                release_ms=100.0
            ),
            
            # 4. Reverb (Subtle Studio - becomes stereo spread)
            Reverb(room_size=room_size, wet_level=wet_level),
            
            # 5. Safety Limiter (Ceiling -1.0dBFS)
            Limiter(threshold_db=-1.0)
        ])
        
        # Pedalboard expects (channels, samples)
        y_input = y.T
        effected = board(y_input, sr)
        y_output = effected.T
        
        # Guardrail: Assert duration stable
        if len(y_output) != len(y):
             logger.warning(f"Duration mismatch after vocal chain ({len(y_output)} vs {len(y)})")

        return y_output
        
    except ImportError:
        logger.warning("Pedalboard not installed. Skipping vocal chain.")
        return y

def clean_audio_segment(segment: AudioSegment, silence_threshold=-50.0) -> AudioSegment:
    """
    Trims silence from both ends and normalizes the segment to -1.0 dB.
    """
    try:
        # Trim silence
        trimmed = strip_silence(segment, silence_thresh=silence_threshold, padding=100)
        
        # Normalize to -1.0 dB
        normalized = normalize(trimmed, headroom=1.0)
        
        return normalized
    except Exception as e:
        logger.warning(f"Failed to clean audio segment: {e}")
        return segment

def stitch_with_crossfade(chunks: list[AudioSegment], crossfade_ms: int = 300) -> AudioSegment:
    """
    Stitches multiple AudioSegments together with crossfades.
    Assumes no overlap in the source chunks (crossfade is applied at the junction).
    """
    if not chunks:
        return AudioSegment.empty()
    
    combined = chunks[0]
    for next_chunk in chunks[1:]:
        # if next_chunk is too short for crossfade, adjust
        actual_cf = min(crossfade_ms, len(combined) // 2, len(next_chunk) // 2)
        combined = combined.append(next_chunk, crossfade=actual_cf)
        
    return combined

def master_to_mp3(input_wav, output_mp3, target_lufs=-14, target_peak=-1.5):
    """
    Applies 2-pass loudness normalization and exports to 320kbps MP3 using FFmpeg.
    """
    import subprocess
    import re
    import json
    
    logger.info(f"Mastering {input_wav} to {output_mp3}...")
    
    # Pass 1: Measure
    measure_cmd = [
        "ffmpeg", "-i", input_wav,
        "-af", f"loudnorm=I={target_lufs}:TP={target_peak}:LRA=11:print_format=json",
        "-f", "null", "-"
    ]
    
    try:
        result = subprocess.run(measure_cmd, capture_output=True, text=True, check=True)
        # Extract JSON from stderr
        json_match = re.search(r"\{.*\}", result.stderr, re.DOTALL)
        if not json_match:
            raise ValueError("Loudnorm measurement failed.")
            
        stats = json.loads(json_match.group())
        
        # Pass 2: Apply
        apply_cmd = [
            "ffmpeg", "-y", "-i", input_wav,
            "-af", (
                f"loudnorm=I={target_lufs}:TP={target_peak}:LRA=11:"
                f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                f"offset={stats['target_offset']}"
            ),
            "-codec:a", "libmp3lame", "-b:a", "320k",
            "-metadata", "title=MeloDub Output",
            "-metadata", "comment=Translated by MeloDub",
            output_mp3
        ]
        subprocess.run(apply_cmd, check=True)
        return True
    except Exception as e:
        logger.error(f"Mastering failed: {e}")
        return False
