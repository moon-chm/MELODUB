import os
import logging
import torch
import numpy as np
import librosa
import soundfile as sf
from TTS.api import TTS
from datetime import datetime

logger = logging.getLogger("MELODUB.services.xtts")

class XTTSService:
    def __init__(self, device="cpu", model_name="tts_models/multilingual/multi-dataset/xtts_v2"):
        self.device = device
        self.model_name = model_name
        self.tts = None

    def load_model(self):
        """Loads XTTS v2 model into memory with minimal necessary stability patches."""
        if self.tts is None:
            # --- MINIMAL STABILITY PATCH (What is Import) ---
            try:
                from transformers.generation.utils import GenerationMixin
                from transformers.generation.configuration_utils import GenerationConfig
                
                _orig_generate = GenerationMixin.generate
                def patched_generate(self, *args, **kwargs):
                    if not hasattr(self, "generation_config") or self.generation_config is None:
                        self.generation_config = GenerationConfig()
                    if not hasattr(self.generation_config, "_from_model_config"):
                        self.generation_config._from_model_config = False
                    return _orig_generate(self, *args, **kwargs)
                GenerationMixin.generate = patched_generate
                
                # --- CRITICAL: Define prepare_inputs_for_generation ---
                def prepare_inputs_for_generation(self, input_ids, **kwargs):
                    return {"input_ids": input_ids, **kwargs}
                GenerationMixin.prepare_inputs_for_generation = prepare_inputs_for_generation
                # -----------------------------------------------------
                
                # Also bypass validation as XTTS model is custom
                GenerationMixin._validate_model_class = lambda self: None
                logger.debug("Applied minimal Transformers generation patch.")
            except Exception as e:
                logger.warning(f"Could not apply minimal Transformers patch: {e}")
            # -------------------------------------------------

            gpu_flag = (self.device == "cuda" and torch.cuda.is_available())
            logger.info(f"Loading XTTS v2 model ({self.model_name}) on {'GPU' if gpu_flag else 'CPU'}...")
            try:
                self.tts = TTS(self.model_name, gpu=gpu_flag)
                if hasattr(self.tts, 'agree_to_terms'):
                    self.tts.agree_to_terms = True
            except TypeError:
                self.tts = TTS(self.model_name, gpu=gpu_flag, agree_to_terms=True)
            except Exception as e:
                logger.error(f"Failed to load XTTS model: {e}")
                return False
        return True

    def score_audio_segments(self, y, sr, segment_duration=10):
        segment_samples = int(segment_duration * sr)
        num_segments = len(y) // segment_samples
        scores = []
        for i in range(num_segments):
            start = i * segment_samples
            end = start + segment_samples
            seg = y[start:end]
            rms = np.sqrt(np.mean(seg**2))
            flatness = np.mean(librosa.feature.spectral_flatness(y=seg))
            noise_floor = np.percentile(np.abs(seg), 10) + 1e-6
            snr = 20 * np.log10(rms / noise_floor)
            silence_ratio = np.mean(np.abs(seg) < (rms * 0.1))
            score = snr * (1 - flatness) * (1 - silence_ratio)
            if np.max(np.abs(seg)) > 0.95: score *= 0.5
            scores.append({"index": i, "score": score, "start": start, "end": end})
        scores.sort(key=lambda x: x['score'], reverse=True)
        return scores

    def create_reference_clip(self, vocals_path, output_path, top_n=3):
        logger.info(f"Analyzing {vocals_path} for best reference segments...")
        y, sr = librosa.load(vocals_path, sr=None)
        scores = self.score_audio_segments(y, sr)
        if not scores: return None
        top_segments = scores[:top_n]
        stitched = []
        for seg_info in top_segments: stitched.append(y[seg_info['start']:seg_info['end']])
        final_ref = np.concatenate(stitched)
        sf.write(output_path, final_ref, sr)
        return output_path

    def synthesize(self, text, speaker_wav, output_path, language="hi"):
        if self.tts is None and not self.load_model(): return False
        try:
            logger.debug(f"Synthesizing: {text[:50]}...")
            self.tts.tts_to_file(
                text=text,
                file_path=output_path,
                speaker_wav=speaker_wav,
                language=language,
                split_sentences=True
            )
            # Ensure file was actually created and has content
            if os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
                return True
            logger.error(f"Synthesis failed: Output file missing or too small: {output_path}")
            return False
        except Exception as e:
            import traceback
            logger.error(f"Synthesis error: {e}")
            logger.error(traceback.format_exc())
            return False
