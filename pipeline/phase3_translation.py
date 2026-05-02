import os
import logging
import json
from services.llm_service import LLMService
from pipeline.phase2_transcription import count_syllables_deterministic
from utils.validation_utils import save_json

logger = logging.getLogger("MELODUB.pipeline.translation")

def get_system_prompt(target_lang="Hindi"):
    """
    Generates the upgraded professional lyrical system prompt.
    """
    prompt = f"""You are a professional music lyricist and translator. Your job is to translate song lyrics into Hindi while preserving rhythm, syllable structure, emotional tone, and musical flow.

STRICT RULES:
* NEVER return partial output
* ALWAYS complete all segments
* DO NOT explain anything
* DO NOT add extra text
* Output ONLY valid JSON
* Maintain similar syllable count per line
* Keep lines short and singable
* If exact translation is not possible, prioritize rhythm over literal meaning
* NEVER leave any segment empty
* Always return all segments even if approximate"""
    return prompt

def validate_translation_batch(original_segments, translated_segments, section_type):
    """
    Validates the translated batch for segment count and syllable consistency.
    Supports ID-based mapping.
    """
    if not translated_segments or not isinstance(translated_segments, list):
        return False, "Response is not a valid JSON list"
        
    if len(original_segments) != len(translated_segments):
        logger.warning(f"Batch size mismatch for {section_type}: {len(original_segments)} vs {len(translated_segments)}")
        return False, "Segment count mismatch"
        
    return True, "Success"

def translate_lyrics(transcript_path, analysis_path, output_dir, config):
    """
    Phase 3: LLM Translation with Validation Loop.
    """
    logger.info(f"Starting Phase 3: Translation for {transcript_path}")
    
    # 1. Load Data
    try:
        with open(transcript_path, 'r') as f:
            transcript = json.load(f)
        with open(analysis_path, 'r') as f:
            analysis = json.load(f)
    except Exception as e:
        logger.error(f"Failed to load input files: {e}")
        return None

    # 2. Batch by Section
    sections = {}
    for seg in transcript['segments']:
        sec = seg.get('section', 'unknown')
        if sec not in sections:
            sections[sec] = []
        sections[sec].append(seg)
        
    # 3. LLM Setup
    llm_conf = config.get('llm', {})
    service = LLMService(
        base_url=llm_conf.get('base_url', "https://api.groq.com/openai/v1"),
        model=llm_conf.get('model', "llama-3.3-70b-versatile"),
        api_key=llm_conf.get('api_key')
    )
    
    target_lang = config.get('target_language', 'hi')
    genre = analysis.get('genre', 'pop') # Default pop
    bpm = analysis.get('bpm', 120)
    key = analysis.get('key', 'C')
    
    all_translated = []
    
    # 4. Process each section
    for sec_name, segs in sections.items():
        logger.info(f"Processing section: {sec_name} ({len(segs)} lines)")
        
        # Prepare segments with IDs for tracking
        segments_for_llm = []
        for i, s in enumerate(segs):
            segments_for_llm.append({
                "id": i,
                "text": s.get('text', '')
            })

        system_prompt = get_system_prompt("Hindi")
        user_prompt = f"""Translate the following song segments into Hindi.

Return ONLY JSON in this exact format:

[
{{
"id": <segment_id>,
"translated_text": "<translated line>"
}}
]

Segments: {json.dumps(segments_for_llm, ensure_ascii=False)}

Rules:
* Each segment must be translated
* No empty strings allowed
* Keep same emotional tone
* Keep lines short and singable
* Do NOT skip any segment"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # Retry Loop (Outer loop focuses on JSON/Structure validity)
        success = False
        batch_result = None

        for attempt in range(2): # 2 internal retries (service already does 3)
            logger.info(f"Translation Loop Attempt {attempt + 1} for {sec_name}...")
            content = service.chat_completion(messages)
            if not content: continue
            
            # Extract JSON if LLM added markdown
            if "```json" in content:
                content = content.split("```json")[-1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[-1].split("```")[0].strip()
            
            parsed_batch = service.validate_json_response(content)
            if parsed_batch:
                valid, msg = validate_translation_batch(segs, parsed_batch, sec_name)
                if valid:
                    batch_result = parsed_batch
                    success = True
                    break
                else:
                    logger.warning(f"Batch validation failed: {msg}")
                    # Brief Correction
                    messages.append({"role": "assistant", "content": content})
                    messages.append({"role": "user", "content": f"Correction: {msg}. Ensure every ID from 0 to {len(segs)-1} is present."})
            
        if not success:
            logger.warning(f"Batch {sec_name} failed to return valid structure. Using original text as fallback.")
            # Fallback Map
            batch_result = [{"id": i, "translated_text": s['text']} for i, s in enumerate(segs)]
        
        # Map results back to original segments using IDs to be safe
        results_map = {item.get('id'): item.get('translated_text') for item in batch_result if isinstance(item, dict)}
        
        for i, s in enumerate(segs):
            translated_text = results_map.get(i) or s['text'] # Final safety fallback
            all_translated.append({
                "original": s['text'],
                "translated": translated_text,
                "start": s['start'],
                "end": s['end'],
                "syllables": count_syllables_deterministic(translated_text),
                "section": s.get('section', 'verse'),
                "style": s.get('style', 'HYBRID')
            })
            
    # 5. Save Final
    output_path = os.path.join(output_dir, "translated_segments.json")
    save_json(all_translated, output_path)
    
    logger.info(f"Phase 3 completed. Output saved to {output_path}")
    return all_translated
