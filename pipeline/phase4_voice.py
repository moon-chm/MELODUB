import os
import logging
import json
import io
import time
import subprocess
import concurrent.futures
from typing import List, Dict
from pydub import AudioSegment
from tqdm import tqdm

from services.remote_xtts_service import RemoteXTTSService
from utils.audio_utils import clean_audio_segment, stitch_with_crossfade

logger = logging.getLogger("MELODUB.pipeline.voice")

def group_segments_into_chunks(segments: List[Dict], target_chars: int = 200, max_duration: float = 30.0) -> List[Dict]:
    """
    Groups individual segments into chunks targeting ~15-20 seconds.
    Also ensures no chunk spans more than max_duration of the original audio.
    """
    chunks = []
    current_segments = []
    current_text = ""
    
    for seg in segments:
        text = seg['translated'].strip()
        if not text: continue
        
        # Conditions to close chunk:
        # 1. Text length exceeds threshold
        # 2. Time span exceeds max_duration
        duration_so_far = 0
        if current_segments:
            duration_so_far = seg['end'] - current_segments[0]['start']

        if current_text and (len(current_text) + len(text) > target_chars * 1.5 or duration_so_far > max_duration):
            chunks.append({
                "text": current_text.strip(),
                "segment_ids": [s.get('id', i) for i, s in enumerate(current_segments)],
                "orig_start": current_segments[0]['start'],
                "orig_end": current_segments[-1]['end']
            })
            current_segments = []
            current_text = ""
            
        current_segments.append(seg)
        current_text += text + " "
        
    if current_segments:
        chunks.append({
            "text": current_text.strip(),
            "segment_ids": [s.get('id', i) for i, s in enumerate(current_segments)],
            "orig_start": current_segments[0]['start'],
            "orig_end": current_segments[-1]['end']
        })
        
    return chunks

def run_voice_pipeline(translated_segments_path, vocals_path, output_dir, config):
    """
    Phase 4: Remote Voice Synthesis with Chunking and Overlap.
    """
    logger.info(f"Starting Phase 4 (Remote Optimization) for {translated_segments_path}")
    
    # 1. Setup
    segments_dir = os.path.join(output_dir, "synthesized_segments")
    os.makedirs(segments_dir, exist_ok=True)
    
    xtts_config = config.get('xtts_remote', {})
    api_url = xtts_config.get('api_url', "http://localhost:8000/synthesize")
    timeout = xtts_config.get('timeout', 60)
    max_retries = xtts_config.get('retries', 2)
    concurrency = xtts_config.get('concurrency', 3)
    crossfade_ms = xtts_config.get('chunking', {}).get('crossfade_ms', 300)
    
    service = RemoteXTTSService(api_url=api_url, timeout=timeout, max_retries=max_retries)
    
    # 2. Reference Audio
    reference_path = os.path.join(output_dir, "speaker_reference.wav")
    if not os.path.exists(reference_path):
        logger.info("Creating reference clip locally...")
        # We reuse the XTTSService's logic for reference scoring if needed, 
        # but for now assume vocals_path is usable as reference.
        reference_path = vocals_path 
        
    # 3. Load Translated Segments
    with open(translated_segments_path, 'r', encoding='utf-8') as f:
        segments_data = json.load(f)
    
    # 4. Segment-Aware Chunking
    chunk_meta = group_segments_into_chunks(segments_data, target_chars=xtts_config.get('chunking', {}).get('target_chars', 200))
    logger.info(f"Total phrases: {len(segments_data)} | Grouped into {len(chunk_meta)} execution chunks")
    
    # 5. Parallel Execution
    audio_chunks: List[AudioSegment] = [None] * len(chunk_meta)
    
    def process_chunk(index, text):
        chunk_start = time.time()
        chunk_path = os.path.join(segments_dir, f"chunk_{index}.mp3")
        voice = "hi-IN-SwaraNeural" # Good Hindi female voice. Try hi-IN-MadhurNeural for male.
        
        import sys
        cmd = [
            sys.executable, "-m", "edge_tts",
            "--voice", voice,
            "--text", text,
            "--write-media", chunk_path
        ]
        
        try:
            logger.info(f"[*] Calling edge-tts | Chunk {index}: '{text[:30]}...'")
            # Run edge-tts via subprocess
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            latency = time.time() - chunk_start
            
            if os.path.exists(chunk_path):
                seg = AudioSegment.from_file(chunk_path)
                duration = len(seg) / 1000.0
                logger.info(f"[Phase4] Chunk {index} | Latency: {latency:.2f}s | Duration: {duration:.2f}s")
                
                # Cleaning: Trim silence and Normalize
                return clean_audio_segment(seg)
            else:
                logger.error(f"[!] Chunk {index} failed. No file produced.")
                return None
                
        except subprocess.CalledProcessError as e:
            logger.error(f"[!] edge-tts Error for chunk {index}: {e.stderr.decode()}")
            return None
        except Exception as e:
            logger.error(f"[!] Unexpected Error in chunk {index}: {e}")
            return None

    logger.info(f"Synthesizing chunks with concurrency={concurrency}...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        future_to_index = {
            executor.submit(process_chunk, i, meta['text']): i 
            for i, meta in enumerate(chunk_meta)
        }
        for future in concurrent.futures.as_completed(future_to_index):
            idx = future_to_index[future]
            audio_chunks[idx] = future.result()

    # 6. Stitching engine with crossfades
    logger.info("Stitching chunks with crossfades...")
    valid_chunks = [c for c in audio_chunks if c is not None]
    
    if len(valid_chunks) < len(audio_chunks) * 0.7:
        logger.critical(f"Phase 4 Critical Failure: Only {len(valid_chunks)}/{len(audio_chunks)} chunks succeeded.")
        return None
        
    final_audio = stitch_with_crossfade(valid_chunks, crossfade_ms=crossfade_ms)
    
    # Final duration guardrail
    total_raw_duration = sum([len(c) for c in valid_chunks]) / 1000.0
    final_duration = len(final_audio) / 1000.0
    logger.info(f"Stitching complete. Raw sum: {total_raw_duration:.2f}s | Final (crossfaded): {final_duration:.2f}s")

    final_vocals_path = os.path.join(output_dir, "raw_synthesized_vocals.wav")
    final_audio.export(final_vocals_path, format="wav")
    
    # 7. Generate Synthesis Map
    synthesis_map = {"chunks": []}
    current_sample = 0
    sr = final_audio.frame_rate
    
    for i, chunk in enumerate(audio_chunks):
        if chunk is None: continue
        
        meta = chunk_meta[i]
        chunk_ms = len(chunk)
        chunk_samples = int(chunk_ms * sr / 1000.0)
        
        # Boundary tracking (in samples)
        synthesis_map["chunks"].append({
            "chunk_id": i,
            "segment_ids": meta["segment_ids"],
            "sample_start": current_sample,
            "sample_end": current_sample + chunk_samples,
            "orig_start": meta["orig_start"],
            "orig_end": meta["orig_end"],
            "text": meta["text"]
        })
        
        # Advance current_sample, accounting for the overlap
        crossfade_samples = int(crossfade_ms * sr / 1000.0)
        if i < len(audio_chunks) - 1:
            current_sample += (chunk_samples - crossfade_samples)
        else:
            current_sample += chunk_samples

    map_path = os.path.join(output_dir, "synthesis_map.json")
    with open(map_path, 'w', encoding='utf-8') as f:
        json.dump(synthesis_map, f, indent=4, ensure_ascii=False)
    
    logger.info(f"Phase 4 completed. Final vocals: {final_vocals_path} | Map: {map_path}")
    return final_vocals_path

if __name__ == "__main__":
    import argparse
    import yaml
    
    parser = argparse.ArgumentParser(description="Phase 4: Remote XTTS Synthesis")
    parser.add_argument("translated_json", help="Path to translated segments JSON")
    parser.add_argument("vocals_wav", help="Path to original vocals (for reference)")
    parser.add_argument("output_dir", help="Output directory")
    parser.add_argument("--config", help="Path to pipeline_config.yaml", required=True)
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    run_voice_pipeline(args.translated_json, args.vocals_wav, args.output_dir, config)
