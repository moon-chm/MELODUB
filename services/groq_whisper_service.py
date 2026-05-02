import os
import requests
import logging
import json
from pydub import AudioSegment

logger = logging.getLogger("MELODUB.services.groq_whisper")

class GroqWhisperService:
    def __init__(self, api_key, model="whisper-large-v3", api_url="https://api.groq.com/openai/v1/audio/transcriptions"):
        self.api_key = api_key
        self.model = model
        self.api_url = api_url

    def transcribe(self, audio_path, force_language=None):
        """
        Transcribes audio using Groq Whisper API.
        """
        logger.info(f"Transcribing via Groq API: {audio_path}")
        
        # 1. Check file size (Groq limit is ~25MB)
        file_size = os.path.getsize(audio_path) / (1024 * 1024)
        processed_path = audio_path
        temp_path = None

        if file_size > 24:
            logger.warning(f"File size {file_size:.2f}MB exceeds Groq limit. Compressing to MP3...")
            temp_path = audio_path.replace(".wav", "_temp.mp3")
            audio = AudioSegment.from_wav(audio_path)
            audio.export(temp_path, format="mp3", bitrate="128k")
            processed_path = temp_path
            logger.info(f"Compressed to {os.path.getsize(processed_path) / (1024*1024):.2f}MB")

        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}"
            }
            
            with open(processed_path, "rb") as f:
                files = {
                    "file": (os.path.basename(processed_path), f),
                    "model": (None, self.model),
                    "response_format": (None, "verbose_json")
                }
                if force_language:
                    files["language"] = (None, force_language)
                
                response = requests.post(self.api_url, headers=headers, files=files, timeout=60)
                response.raise_for_status()
                result = response.json()

            # Normalize Groq output to match WhisperX format (segments list)
            segments = []
            for seg in result.get("segments", []):
                segments.append({
                    "text": seg["text"],
                    "start": seg["start"],
                    "end": seg["end"]
                })

            return {
                "language": result.get("language", "en"),
                "segments": segments
            }

        except Exception as e:
            logger.error(f"Groq Whisper transcription failed: {e}")
            if hasattr(e, 'response') and e.response is not None:
                logger.error(f"Response: {e.response.text}")
            return None
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
