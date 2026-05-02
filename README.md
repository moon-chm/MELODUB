# MELODUB: AI Music Translation Pipeline

MELODUB is a comprehensive AI-powered music translation and dubbing pipeline. It takes an original audio track, separates its components, transcribes and translates the vocals while preserving musical timing, synthesizes new vocals in the target language, and mixes them back with the original instrumentals to produce a seamless translated song.

## 🌟 Key Features

The pipeline is composed of the following sequential phases:
- **Phase 0: Analysis** - Determines baseline properties of the input audio.
- **Phase 1: Separation** - Leverages advanced models (like Demucs) to split audio into Vocals and Instrumentals.
- **Phase 2: Transcription** - Extracts lyrics from the vocal track with precise word-level or phrase-level timestamps.
- **Phase 3: Translation** - Translates lyrics to the target language, ensuring rhythmic structure and tempo are preserved.
- **Phase 4: Voice Synthesis** - Generates high-fidelity synthetic vocals matching the translated lyrics, often maintaining the original vocal character.
- **Phase 5: Alignment** - Time-stretches and aligns the synthesized vocals precisely to the instrumental beat.
- **Phase 6: Mix & Master** - Seamlessly blends the aligned vocals and instrumentals, applying EQ and effects for a professional finish.

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- Recommended: High-performance GPU for local inference (though fallback strategies may apply).

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/moon-chm/MELODUB.git
   cd MELODUB
   ```
2. Set up your virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Set up environment variables:
   Create a `.env` file in the root directory with necessary API keys and configurations.

### Usage
Run the main pipeline by specifying your input audio file:
```bash
python main.py path/to/your/song.mp3
```

**Optional Arguments:**
- `--output-dir`: Specify a custom directory for output files.
- `--phase1-only`: Stop the pipeline after stem separation.
- `--skip-phase1` to `--skip-phase5`: Skip specific phases of the pipeline for debugging or selective processing.

## 📁 Project Structure

- `main.py` - The entry point for the MELODUB pipeline.
- `pipeline/` - Contains the logic for each distinct phase (Phase 0 to Phase 6).
- `configs/` - Configuration YAML files for model parameters and pipeline settings.
- `scripts/` - Auxiliary scripts for setup and maintenance.
- `utils/` - Utility functions used across multiple phases.

## 🛡️ Architecture Highlights
MELODUB dynamically applies runtime patches to essential libraries (like `torchaudio` and `transformers`) to ensure environment stability and cross-compatibility with the latest PyTorch versions, mitigating common multimedia framework bottlenecks.

## 🤝 Contributing
Contributions are welcome! Please ensure any feature additions include appropriate updates to the phase workflow and respect the existing `pipeline_config.yaml` structures.

## 📝 License
This project is open-source. Please see the `LICENSE` file for more details.
