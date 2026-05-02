import os
import logging
import syllables
import librosa
import numpy as np
# from services.whisperx_service import WhisperXService (Moved inside run_transcription_pipeline)
from utils.validation_utils import save_json, logger as val_logger
import json

logger = logging.getLogger("MELODUB.pipeline.transcription")

def count_syllables_deterministic(text):
    """
    Counts syllables using rule-based 'syllables' library with fallback.
    """
    try:
        count = 0
        words = text.split()
        for word in words:
            # Clean punctuation
            clean_word = "".join(c for c in word if c.isalnum())
            if not clean_word:
                continue
            
            s_count = syllables.estimate(clean_word)
            if s_count == 0:
                # Fallback: simple vowel group count
                import re
                s_count = len(re.findall(r'[aeiouy]+', clean_word.lower()))
            count += max(1, s_count)
        return count
    except Exception as e:
        logger.warning(f"Syllable estimation failed for '{text}': {e}")
        return 1 # Minimal fallback

def detect_vocal_style(y, sr, start_time, end_time, thresholds=(30, 100)):
    """
    Detects vocal style based on F0 (pitch) variance.
    Thresholds: <30 Hz variance = RAP, >100 Hz variance = SUNG, else HYBRID.
    """
    try:
        # Extract the segment
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        segment = y[start_sample:end_sample]
        
        if len(segment) < sr * 0.1: # Too short to analyze
            return "HYBRID"
            
        # Extract F0 using pYIN
        f0, voiced_flag, voiced_probs = librosa.pyin(
            segment, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr
        )
        
        # Filter only voiced frames
        voiced_f0 = f0[voiced_flag]
        
        if len(voiced_f0) < 3:
            return "RAP" # Likely percussive / unvoiced
            
        # Calculate standard deviation (variance in Hz)
        variance = np.std(voiced_f0)
        
        if variance > thresholds[1]:
            return "SUNG"
        elif variance < thresholds[0]:
            return "RAP"
        else:
            return "HYBRID"
            
    except Exception as e:
        logger.warning(f"Style detection failed for segment {start_time}-{end_time}: {e}")
        return "HYBRID"

def run_transcription_pipeline(vocals_path, output_dir, analysis_path, config, skip_transcription=False):
    """
    Phase 2: Transcription, Timing, and Enrichment.
    """
    logger.info(f"Starting Phase 2: {'Enrichment' if skip_transcription else 'Transcription'} for {vocals_path}")
    
    transcript_path = os.path.join(output_dir, "transcript_enriched.json")
    
    # 1. Load Analysis Metadata (Phase 0)
    try:
        with open(analysis_path, 'r') as f:
            analysis_data = json.load(f)
    except Exception as e:
        logger.warning(f"Could not load analysis.json: {e}. Section mapping will be disabled.")
        analysis_data = {}

    result = None
    if skip_transcription:
        # Load existing (raw) transcript
        if not os.path.exists(transcript_path):
            logger.error(f"Cannot skip transcription: {transcript_path} not found.")
            return None
        logger.info(f"Loading raw transcript from {transcript_path} for enrichment...")
        try:
            with open(transcript_path, 'r') as f:
                result = json.load(f)
        except Exception as e:
            logger.error(f"Failed to load raw transcript: {e}")
            return None
    else:
        # 2. Groq Whisper Transcription (Cloud Optimized)
        gw_config = config['models'].get('groq_whisper', {})
        api_key = config.get('llm', {}).get('api_key') # Reusing the LLM API key
        
        from services.groq_whisper_service import GroqWhisperService
        service = GroqWhisperService(
            api_key=api_key,
            model=gw_config.get('model', 'whisper-large-v3'),
            api_url=gw_config.get('api_url')
        )
        
        force_lang = config.get('force_language')
        result = service.transcribe(vocals_path, force_language=force_lang)
    
    if not result:
        logger.error("Phase 2: Data retrieval failed.")
        return None

    # 3. Load audio for style detection
    logger.info("Performing Enrichment: Syllable counting and Style detection...")
    y, sr = librosa.load(vocals_path, sr=None)
    
    enriched_segments = []
    
    # 4. Enrich segments
    for seg in result['segments']:
        text = seg['text'].strip()
        start = seg['start']
        end = seg['end']
        
        # Syllable Count
        s_count = count_syllables_deterministic(text)
        
        # Style Detection
        style = detect_vocal_style(y, sr, start, end)
        
        # Section Mapping
        section = "verse" # Default
        # TODO: Implement overlap logic with analysis_data['sections'] if available
        
        enriched_segments.append({
            "text": text,
            "start": round(start, 3),
            "end": round(end, 3),
            "words": seg.get('words', []),
            "syllables": s_count,
            "section": section,
            "style": style
        })
        
    output_data = {
        "language": result['language'],
        "segments": enriched_segments,
        "metadata": {
            "vocals_file": vocals_path,
            "timestamp": str(os.path.getmtime(vocals_path)),
            "enriched": True
        }
    }
    
    save_json(output_data, transcript_path)
    
    logger.info(f"Phase 2 completed. Enriched transcript saved to {transcript_path}")
    return output_data
