# Quran Audio Splitter 🕌

Extract Arabic text from Quran recitation audio using OpenAI's Whisper API and automatically split the audio by Surah (chapter) or Para (Juz).

## Features

- **Arabic Speech Recognition**: Uses OpenAI Whisper for accurate Arabic/Quranic transcription
- **Automatic Surah Detection**: Detects Surah boundaries using Bismillah patterns and distinctive openings
- **Audio Splitting**: Automatically splits your MP3 into separate files per Surah
- **Large File Support**: Handles files larger than Whisper's 25MB limit by chunking
- **Detailed Output**: Saves transcription with timestamps, detected boundaries, and full text

## Quick Start

### 1. Install Dependencies

```bash
# Install Python packages
pip install openai pydub

# Install ffmpeg (required for audio processing)
# Ubuntu/Debian:
sudo apt install ffmpeg

# macOS:
brew install ffmpeg

# Windows:
# Download from https://ffmpeg.org/download.html
```

### 2. Run the Splitter

**Simple Version (recommended for quick use):**
```bash
python simple_splitter.py your_quran.mp3 YOUR_OPENAI_API_KEY ./output
```

**Full Version (more options):**
```bash
python quran_splitter.py your_quran.mp3 --api-key YOUR_OPENAI_API_KEY --output-dir ./output
```

### 3. Output

The script creates:
```
output/
├── 001_Al-Fatihah.mp3      # Split audio files
├── 002_Al-Baqarah.mp3
├── ...
├── transcription.json      # Full transcription with timestamps
├── boundaries.json         # Detected Surah boundaries
└── full_text.txt           # Plain text transcription
```

## Usage Options

### Environment Variable
```bash
export OPENAI_API_KEY="sk-your-key"
python simple_splitter.py quran.mp3 $OPENAI_API_KEY
```

### As Python Module
```python
from quran_splitter import QuranAudioSplitter

splitter = QuranAudioSplitter(
    api_key="your-openai-key",
    output_dir="./my_output"
)

result = splitter.process("quran_recitation.mp3")

print(f"Detected {len(result['surahs'])} Surahs")
for surah in result['surahs']:
    print(f"  {surah.surah_number}: {surah.english_name}")
```

## How It Works

1. **Transcription**: Sends audio to Whisper API with Arabic language setting
2. **Detection**: Scans transcription for:
   - بسم الله الرحمن الرحيم (Bismillah)
   - Distinctive Surah openings (e.g., الحمد لله رب العالمين for Al-Fatihah)
3. **Splitting**: Uses detected timestamps to cut audio into separate files

## Supported Surah Markers

The system recognizes:
- All 114 Surah names (Arabic & English)
- Bismillah patterns (various spellings)
- Distinctive opening verses for major Surahs
- Para (Juz) boundaries

## Troubleshooting

### "No Surah boundaries detected"
- The audio might not start with Bismillah
- Audio quality might affect recognition
- Check `transcription.json` for timestamps and split manually

### Large files taking too long
- Files >25MB are split into 10-minute chunks
- Each chunk requires a separate API call
- Consider splitting very long recordings manually first

### Audio format issues
- Ensure ffmpeg is installed correctly
- Try converting to standard MP3 first: `ffmpeg -i input.wav -b:a 192k output.mp3`

## API Costs

OpenAI Whisper pricing: ~$0.006 per minute of audio
- 1-hour recitation ≈ $0.36
- Full Quran (~60 hours) ≈ $21.60

## License

MIT License - Feel free to use and modify.

## Contributing

Pull requests welcome! Areas for improvement:
- Better Surah detection using verse patterns
- Support for more audio formats
- Offline transcription option (local Whisper)
