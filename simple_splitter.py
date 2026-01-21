"""
Simple Quran Audio Splitter - Quick Start Version
==================================================
Minimal script to extract text from Quran MP3 and split by Surah.

Usage:
    python simple_splitter.py your_quran.mp3 YOUR_OPENAI_API_KEY

Requirements:
    pip install openai pydub
    # Also needs ffmpeg installed on system
"""

import os
import sys
import json
import re
from pathlib import Path
from openai import OpenAI
from pydub import AudioSegment


def transcribe_audio(client, audio_path, verbose=True):
    """Transcribe Arabic audio using Whisper API with timestamps."""
    if verbose:
        print(f"🎙️ Transcribing: {audio_path}")
    
    # Check file size - Whisper has 25MB limit
    file_size = os.path.getsize(audio_path)
    max_size = 25 * 1024 * 1024
    
    if file_size > max_size:
        return transcribe_large_audio(client, audio_path, verbose)
    
    with open(audio_path, "rb") as audio_file:
        response = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            language="ar",
            response_format="verbose_json",
            timestamp_granularities=["segment"]
        )
    
    if verbose:
        print(f"✅ Got {len(response.segments)} segments")
    
    return {
        "text": response.text,
        "segments": [
            {
                "text": seg.text,
                "start": seg.start,
                "end": seg.end
            }
            for seg in response.segments
        ]
    }


def transcribe_large_audio(client, audio_path, verbose=True):
    """Handle audio files larger than 25MB by chunking."""
    if verbose:
        print("📦 File too large, splitting into chunks...")
    
    audio = AudioSegment.from_file(audio_path)
    chunk_duration = 10 * 60 * 1000  # 10 minutes
    
    all_segments = []
    all_text = []
    temp_dir = Path(audio_path).parent / "_temp_chunks"
    temp_dir.mkdir(exist_ok=True)
    
    try:
        for i in range(0, len(audio), chunk_duration):
            chunk = audio[i:i + chunk_duration]
            offset = i / 1000  # Convert to seconds
            
            chunk_path = temp_dir / f"chunk_{i}.mp3"
            chunk.export(str(chunk_path), format="mp3")
            
            if verbose:
                print(f"  Processing chunk {i // chunk_duration + 1}...")
            
            with open(chunk_path, "rb") as f:
                response = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=f,
                    language="ar",
                    response_format="verbose_json",
                    timestamp_granularities=["segment"]
                )
            
            all_text.append(response.text)
            for seg in response.segments:
                all_segments.append({
                    "text": seg.text,
                    "start": seg.start + offset,
                    "end": seg.end + offset
                })
            
            chunk_path.unlink()
    finally:
        if temp_dir.exists():
            for f in temp_dir.iterdir():
                f.unlink()
            temp_dir.rmdir()
    
    return {
        "text": " ".join(all_text),
        "segments": all_segments
    }


def detect_surah_boundaries(segments, verbose=True):
    """
    Detect Surah boundaries using Bismillah pattern and known openings.
    Returns list of (start_time, end_time, surah_name) tuples.
    """
    if verbose:
        print("🔍 Detecting Surah boundaries...")
    
    # Bismillah pattern - various spellings
    bismillah_pattern = re.compile(
        r'بسم\s*الله\s*الرحم[نا]ن?\s*الرحيم',
        re.UNICODE
    )
    
    # Well-known Surah openings for better detection
    surah_markers = {
        r'الحمد\s*لله\s*رب\s*العالمين': ("Al-Fatihah", 1),
        r'يس\s*والقرآن': ("Ya-Sin", 36),
        r'تبارك\s*الذي\s*بيده\s*الملك': ("Al-Mulk", 67),
        r'الرحمن\s*علم\s*القرآن': ("Ar-Rahman", 55),
        r'قل\s*هو\s*الله\s*أحد': ("Al-Ikhlas", 112),
        r'قل\s*أعوذ\s*برب\s*الفلق': ("Al-Falaq", 113),
        r'قل\s*أعوذ\s*برب\s*الناس': ("An-Nas", 114),
    }
    
    boundaries = []
    
    for i, seg in enumerate(segments):
        text = seg["text"]
        
        # Check for Bismillah
        if bismillah_pattern.search(text):
            # Determine which Surah this might be
            surah_name = "Unknown Surah"
            surah_num = len(boundaries) + 1
            
            # Check upcoming text for known markers
            upcoming_text = " ".join(s["text"] for s in segments[i:i+3])
            
            for pattern, (name, num) in surah_markers.items():
                if re.search(pattern, upcoming_text, re.UNICODE):
                    surah_name = name
                    surah_num = num
                    break
            
            boundaries.append({
                "start": seg["start"],
                "name": surah_name,
                "number": surah_num,
                "index": i
            })
            
            if verbose:
                mins = int(seg["start"] // 60)
                secs = int(seg["start"] % 60)
                print(f"  📖 Found: {surah_name} at {mins}:{secs:02d}")
    
    # Calculate end times
    result = []
    for i, b in enumerate(boundaries):
        if i + 1 < len(boundaries):
            end_time = boundaries[i + 1]["start"]
        else:
            end_time = segments[-1]["end"] if segments else b["start"]
        
        result.append({
            "name": b["name"],
            "number": b["number"],
            "start": b["start"],
            "end": end_time
        })
    
    if verbose:
        print(f"✅ Found {len(result)} Surah boundaries")
    
    return result


def split_audio(audio_path, boundaries, output_dir, verbose=True):
    """Split audio file based on detected boundaries."""
    if verbose:
        print(f"\n✂️ Splitting audio into {len(boundaries)} files...")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    audio = AudioSegment.from_file(audio_path)
    output_files = []
    
    for b in boundaries:
        start_ms = int(b["start"] * 1000)
        end_ms = int(b["end"] * 1000)
        
        # Add small buffer
        start_ms = max(0, start_ms - 50)
        end_ms = min(len(audio), end_ms + 50)
        
        segment = audio[start_ms:end_ms]
        
        # Clean filename
        safe_name = b["name"].replace("'", "").replace(" ", "_")
        filename = f"{b['number']:03d}_{safe_name}.mp3"
        output_path = output_dir / filename
        
        segment.export(
            str(output_path),
            format="mp3",
            bitrate="192k"
        )
        
        output_files.append(str(output_path))
        
        if verbose:
            duration = (end_ms - start_ms) / 1000
            mins = int(duration // 60)
            secs = int(duration % 60)
            print(f"  ✅ {filename} ({mins}:{secs:02d})")
    
    return output_files


def main(audio_path, api_key, output_dir="./output"):
    """Main pipeline: transcribe → detect → split."""
    print("=" * 50)
    print("🕌 Quran Audio Splitter")
    print("=" * 50)
    
    # Initialize OpenAI client
    client = OpenAI(api_key=api_key)
    
    # Step 1: Transcribe
    transcription = transcribe_audio(client, audio_path)
    
    # Save transcription
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    with open(output_path / "transcription.json", "w", encoding="utf-8") as f:
        json.dump(transcription, f, ensure_ascii=False, indent=2)
    print(f"📄 Saved: {output_path / 'transcription.json'}")
    
    with open(output_path / "full_text.txt", "w", encoding="utf-8") as f:
        f.write(transcription["text"])
    print(f"📄 Saved: {output_path / 'full_text.txt'}")
    
    # Step 2: Detect Surah boundaries
    boundaries = detect_surah_boundaries(transcription["segments"])
    
    if not boundaries:
        print("\n⚠️ No Surah boundaries detected!")
        print("The audio might not contain recognizable Bismillah markers.")
        print("You can manually split using the timestamps in transcription.json")
        return
    
    # Save boundaries
    with open(output_path / "boundaries.json", "w", encoding="utf-8") as f:
        json.dump(boundaries, f, ensure_ascii=False, indent=2)
    print(f"📄 Saved: {output_path / 'boundaries.json'}")
    
    # Step 3: Split audio
    output_files = split_audio(audio_path, boundaries, output_dir)
    
    print("\n" + "=" * 50)
    print(f"✅ Done! {len(output_files)} files created in {output_dir}")
    print("=" * 50)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python simple_splitter.py <audio.mp3> <openai_api_key> [output_dir]")
        print("\nExample:")
        print("  python simple_splitter.py quran_recitation.mp3 sk-xxx ./output")
        sys.exit(1)
    
    audio_file = sys.argv[1]
    api_key = sys.argv[2]
    output_dir = sys.argv[3] if len(sys.argv) > 3 else "./output"
    
    if not Path(audio_file).exists():
        print(f"❌ File not found: {audio_file}")
        sys.exit(1)
    
    main(audio_file, api_key, output_dir)
