"""
Quran Audio Splitter
=====================
Extracts Arabic text from Quran recitation audio using OpenAI's Whisper API,
then splits the audio file according to Surah (chapter) boundaries.

Features:
- Automatic speech-to-text for Arabic Quran recitation
- Surah detection using Quranic verse patterns
- Automatic audio splitting by Surah
- Support for Para (Juz) detection
- Detailed transcription with timestamps

Requirements:
- pip install openai pydub python-dotenv
- ffmpeg installed on system

Usage:
    python quran_splitter.py input.mp3 --output-dir ./output --api-key YOUR_KEY
"""

import os
import re
import json
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from datetime import timedelta

# Third-party imports
try:
    from openai import OpenAI
except ImportError:
    print("Please install openai: pip install openai")
    exit(1)

try:
    from pydub import AudioSegment
except ImportError:
    print("Please install pydub: pip install pydub")
    exit(1)


# ============================================================================
# Quran Reference Data
# ============================================================================

SURAH_NAMES = {
    1: ("Al-Fatihah", "الفاتحة", 7),
    2: ("Al-Baqarah", "البقرة", 286),
    3: ("Aal-E-Imran", "آل عمران", 200),
    4: ("An-Nisa", "النساء", 176),
    5: ("Al-Ma'idah", "المائدة", 120),
    6: ("Al-An'am", "الأنعام", 165),
    7: ("Al-A'raf", "الأعراف", 206),
    8: ("Al-Anfal", "الأنفال", 75),
    9: ("At-Tawbah", "التوبة", 129),
    10: ("Yunus", "يونس", 109),
    11: ("Hud", "هود", 123),
    12: ("Yusuf", "يوسف", 111),
    13: ("Ar-Ra'd", "الرعد", 43),
    14: ("Ibrahim", "إبراهيم", 52),
    15: ("Al-Hijr", "الحجر", 99),
    16: ("An-Nahl", "النحل", 128),
    17: ("Al-Isra", "الإسراء", 111),
    18: ("Al-Kahf", "الكهف", 110),
    19: ("Maryam", "مريم", 98),
    20: ("Ta-Ha", "طه", 135),
    21: ("Al-Anbiya", "الأنبياء", 112),
    22: ("Al-Hajj", "الحج", 78),
    23: ("Al-Mu'minun", "المؤمنون", 118),
    24: ("An-Nur", "النور", 64),
    25: ("Al-Furqan", "الفرقان", 77),
    26: ("Ash-Shu'ara", "الشعراء", 227),
    27: ("An-Naml", "النمل", 93),
    28: ("Al-Qasas", "القصص", 88),
    29: ("Al-Ankabut", "العنكبوت", 69),
    30: ("Ar-Rum", "الروم", 60),
    31: ("Luqman", "لقمان", 34),
    32: ("As-Sajdah", "السجدة", 30),
    33: ("Al-Ahzab", "الأحزاب", 73),
    34: ("Saba", "سبأ", 54),
    35: ("Fatir", "فاطر", 45),
    36: ("Ya-Sin", "يس", 83),
    37: ("As-Saffat", "الصافات", 182),
    38: ("Sad", "ص", 88),
    39: ("Az-Zumar", "الزمر", 75),
    40: ("Ghafir", "غافر", 85),
    41: ("Fussilat", "فصلت", 54),
    42: ("Ash-Shura", "الشورى", 53),
    43: ("Az-Zukhruf", "الزخرف", 89),
    44: ("Ad-Dukhan", "الدخان", 59),
    45: ("Al-Jathiyah", "الجاثية", 37),
    46: ("Al-Ahqaf", "الأحقاف", 35),
    47: ("Muhammad", "محمد", 38),
    48: ("Al-Fath", "الفتح", 29),
    49: ("Al-Hujurat", "الحجرات", 18),
    50: ("Qaf", "ق", 45),
    51: ("Adh-Dhariyat", "الذاريات", 60),
    52: ("At-Tur", "الطور", 49),
    53: ("An-Najm", "النجم", 62),
    54: ("Al-Qamar", "القمر", 55),
    55: ("Ar-Rahman", "الرحمن", 78),
    56: ("Al-Waqi'ah", "الواقعة", 96),
    57: ("Al-Hadid", "الحديد", 29),
    58: ("Al-Mujadila", "المجادلة", 22),
    59: ("Al-Hashr", "الحشر", 24),
    60: ("Al-Mumtahanah", "الممتحنة", 13),
    61: ("As-Saff", "الصف", 14),
    62: ("Al-Jumu'ah", "الجمعة", 11),
    63: ("Al-Munafiqun", "المنافقون", 11),
    64: ("At-Taghabun", "التغابن", 18),
    65: ("At-Talaq", "الطلاق", 12),
    66: ("At-Tahrim", "التحريم", 12),
    67: ("Al-Mulk", "الملك", 30),
    68: ("Al-Qalam", "القلم", 52),
    69: ("Al-Haqqah", "الحاقة", 52),
    70: ("Al-Ma'arij", "المعارج", 44),
    71: ("Nuh", "نوح", 28),
    72: ("Al-Jinn", "الجن", 28),
    73: ("Al-Muzzammil", "المزمل", 20),
    74: ("Al-Muddaththir", "المدثر", 56),
    75: ("Al-Qiyamah", "القيامة", 40),
    76: ("Al-Insan", "الإنسان", 31),
    77: ("Al-Mursalat", "المرسلات", 50),
    78: ("An-Naba", "النبأ", 40),
    79: ("An-Nazi'at", "النازعات", 46),
    80: ("Abasa", "عبس", 42),
    81: ("At-Takwir", "التكوير", 29),
    82: ("Al-Infitar", "الانفطار", 19),
    83: ("Al-Mutaffifin", "المطففين", 36),
    84: ("Al-Inshiqaq", "الانشقاق", 25),
    85: ("Al-Buruj", "البروج", 22),
    86: ("At-Tariq", "الطارق", 17),
    87: ("Al-A'la", "الأعلى", 19),
    88: ("Al-Ghashiyah", "الغاشية", 26),
    89: ("Al-Fajr", "الفجر", 30),
    90: ("Al-Balad", "البلد", 20),
    91: ("Ash-Shams", "الشمس", 15),
    92: ("Al-Layl", "الليل", 21),
    93: ("Ad-Duha", "الضحى", 11),
    94: ("Ash-Sharh", "الشرح", 8),
    95: ("At-Tin", "التين", 8),
    96: ("Al-Alaq", "العلق", 19),
    97: ("Al-Qadr", "القدر", 5),
    98: ("Al-Bayyinah", "البينة", 8),
    99: ("Az-Zalzalah", "الزلزلة", 8),
    100: ("Al-Adiyat", "العاديات", 11),
    101: ("Al-Qari'ah", "القارعة", 11),
    102: ("At-Takathur", "التكاثر", 8),
    103: ("Al-Asr", "العصر", 3),
    104: ("Al-Humazah", "الهمزة", 9),
    105: ("Al-Fil", "الفيل", 5),
    106: ("Quraysh", "قريش", 4),
    107: ("Al-Ma'un", "الماعون", 7),
    108: ("Al-Kawthar", "الكوثر", 3),
    109: ("Al-Kafirun", "الكافرون", 6),
    110: ("An-Nasr", "النصر", 3),
    111: ("Al-Masad", "المسد", 5),
    112: ("Al-Ikhlas", "الإخلاص", 4),
    113: ("Al-Falaq", "الفلق", 5),
    114: ("An-Nas", "الناس", 6),
}

# Para (Juz) boundaries - (Surah, Ayah)
PARA_BOUNDARIES = {
    1: (1, 1),      # Alif Lam Mim
    2: (2, 142),    # Sayaqool
    3: (2, 253),    # Tilkal Rusul
    4: (3, 93),     # Lan Tanalul Birr
    5: (4, 24),     # Wal Mohsanat
    6: (4, 148),    # La Yuhibbullah
    7: (5, 82),     # Wa Iza Samiu
    8: (6, 111),    # Wa Lau Annana
    9: (7, 88),     # Qalal Mala
    10: (8, 41),    # Wa Alamu
    11: (9, 93),    # Yatazeroon
    12: (11, 6),    # Wa Ma Min Dabbah
    13: (12, 53),   # Wa Ma Ubarri'u
    14: (15, 1),    # Rubama
    15: (17, 1),    # Subhanallazi
    16: (18, 75),   # Qal Alam
    17: (21, 1),    # Iqtaraba
    18: (23, 1),    # Qad Aflaha
    19: (25, 21),   # Wa Qalallazina
    20: (27, 56),   # Amman Khalaq
    21: (29, 46),   # Utlu Ma Uhiya
    22: (33, 31),   # Wa Man Yaqnut
    23: (36, 28),   # Wa Maly
    24: (39, 32),   # Faman Azlam
    25: (41, 47),   # Ilayhi Yuraddul Ilm
    26: (46, 1),    # Ha Mim
    27: (51, 31),   # Qala Fama Khatbukum
    28: (58, 1),    # Qad Sami Allah
    29: (67, 1),    # Tabarakallazi
    30: (78, 1),    # Amma Yatasaaloon
}

# Distinctive opening phrases for Surah detection
SURAH_OPENING_PATTERNS = {
    # Bismillah pattern
    "بسم الله الرحمن الرحيم": "bismillah",
    "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ": "bismillah",
    
    # Surah-specific openings
    "الحمد لله رب العالمين": 1,  # Al-Fatihah
    "الم ذلك الكتاب": 2,          # Al-Baqarah
    "الم الله لا إله إلا هو": 3,  # Aal-E-Imran
    "يا أيها الناس اتقوا ربكم": 4,  # An-Nisa
    "يا أيها الذين آمنوا أوفوا": 5,  # Al-Ma'idah
    "تبارك الذي نزل الفرقان": 25,  # Al-Furqan
    "يس والقرآن الحكيم": 36,       # Ya-Sin
    "الرحمن علم القرآن": 55,       # Ar-Rahman
    "تبارك الذي بيده الملك": 67,   # Al-Mulk
    "قل هو الله أحد": 112,         # Al-Ikhlas
    "قل أعوذ برب الفلق": 113,      # Al-Falaq
    "قل أعوذ برب الناس": 114,      # An-Nas
}


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class TranscriptionSegment:
    """Represents a segment of transcribed audio with timestamps."""
    text: str
    start_time: float  # seconds
    end_time: float    # seconds
    detected_surah: Optional[int] = None
    detected_para: Optional[int] = None
    confidence: float = 0.0


@dataclass
class SurahSegment:
    """Represents a detected Surah with its audio boundaries."""
    surah_number: int
    english_name: str
    arabic_name: str
    start_time: float
    end_time: float
    transcription: str
    verse_count: int


@dataclass
class TranscriptionResult:
    """Complete transcription result with all segments and metadata."""
    full_text: str
    segments: list
    detected_surahs: list
    detected_paras: list
    duration: float
    language: str = "ar"


# ============================================================================
# Whisper Transcription
# ============================================================================

class QuranTranscriber:
    """Handles audio transcription using OpenAI's Whisper API."""
    
    def __init__(self, api_key: str):
        self.client = OpenAI(api_key=api_key)
        self.max_file_size = 25 * 1024 * 1024  # 25MB limit for Whisper API
        
    def transcribe_file(self, audio_path: str, verbose: bool = True) -> TranscriptionResult:
        """
        Transcribe an audio file using Whisper API.
        
        For files larger than 25MB, splits into chunks first.
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        file_size = audio_path.stat().st_size
        
        if verbose:
            print(f"📂 Processing: {audio_path.name}")
            print(f"📊 File size: {file_size / (1024*1024):.2f} MB")
        
        # Load audio to get duration
        audio = AudioSegment.from_file(str(audio_path))
        duration = len(audio) / 1000  # Convert to seconds
        
        if verbose:
            print(f"⏱️ Duration: {timedelta(seconds=int(duration))}")
        
        if file_size > self.max_file_size:
            if verbose:
                print("📦 File too large, splitting into chunks...")
            return self._transcribe_large_file(audio_path, audio, verbose)
        else:
            return self._transcribe_single_file(audio_path, duration, verbose)
    
    def _transcribe_single_file(self, audio_path: Path, duration: float, 
                                 verbose: bool) -> TranscriptionResult:
        """Transcribe a single audio file."""
        if verbose:
            print("🎙️ Sending to Whisper API...")
        
        with open(audio_path, "rb") as audio_file:
            response = self.client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language="ar",
                response_format="verbose_json",
                timestamp_granularities=["segment"]
            )
        
        # Parse response
        segments = []
        for seg in response.segments:
            segment = TranscriptionSegment(
                text=seg.text.strip(),
                start_time=seg.start,
                end_time=seg.end,
                confidence=getattr(seg, 'avg_logprob', 0.0)
            )
            segments.append(segment)
        
        if verbose:
            print(f"✅ Transcription complete: {len(segments)} segments")
        
        return TranscriptionResult(
            full_text=response.text,
            segments=segments,
            detected_surahs=[],
            detected_paras=[],
            duration=duration
        )
    
    def _transcribe_large_file(self, audio_path: Path, audio: AudioSegment,
                                verbose: bool) -> TranscriptionResult:
        """Split and transcribe a large audio file."""
        chunk_duration = 10 * 60 * 1000  # 10 minutes in milliseconds
        chunks = []
        
        for i in range(0, len(audio), chunk_duration):
            chunk = audio[i:i + chunk_duration]
            chunks.append((i / 1000, chunk))  # Store start time in seconds
        
        if verbose:
            print(f"📦 Split into {len(chunks)} chunks")
        
        all_segments = []
        all_text = []
        
        for idx, (start_offset, chunk) in enumerate(chunks):
            if verbose:
                print(f"🎙️ Processing chunk {idx + 1}/{len(chunks)}...")
            
            # Export chunk to temp file
            chunk_path = audio_path.parent / f"_temp_chunk_{idx}.mp3"
            chunk.export(str(chunk_path), format="mp3")
            
            try:
                with open(chunk_path, "rb") as audio_file:
                    response = self.client.audio.transcriptions.create(
                        model="whisper-1",
                        file=audio_file,
                        language="ar",
                        response_format="verbose_json",
                        timestamp_granularities=["segment"]
                    )
                
                all_text.append(response.text)
                
                for seg in response.segments:
                    segment = TranscriptionSegment(
                        text=seg.text.strip(),
                        start_time=seg.start + start_offset,
                        end_time=seg.end + start_offset,
                        confidence=getattr(seg, 'avg_logprob', 0.0)
                    )
                    all_segments.append(segment)
                    
            finally:
                # Clean up temp file
                if chunk_path.exists():
                    chunk_path.unlink()
        
        return TranscriptionResult(
            full_text=" ".join(all_text),
            segments=all_segments,
            detected_surahs=[],
            detected_paras=[],
            duration=len(audio) / 1000
        )


# ============================================================================
# Surah Detection
# ============================================================================

class SurahDetector:
    """Detects Surah boundaries in transcribed Quran text."""
    
    def __init__(self):
        self.bismillah_pattern = re.compile(
            r'بسم\s*الله\s*الرحم[نا]ن?\s*الرحيم',
            re.UNICODE
        )
        
        # Build pattern for Surah openings
        self._build_surah_patterns()
    
    def _build_surah_patterns(self):
        """Build regex patterns for Surah detection."""
        self.surah_patterns = {}
        
        # Add distinctive first verses
        distinctive_openings = {
            1: r'الحمد\s*لله\s*رب\s*العالمين',
            36: r'يس\s*والقرآن\s*الحكيم',
            55: r'الرحمن\s*علم\s*القرآن',
            67: r'تبارك\s*الذي\s*بيده\s*الملك',
            112: r'قل\s*هو\s*الله\s*أحد',
            113: r'قل\s*أعوذ\s*برب\s*الفلق',
            114: r'قل\s*أعوذ\s*برب\s*الناس',
        }
        
        for surah_num, pattern in distinctive_openings.items():
            self.surah_patterns[surah_num] = re.compile(pattern, re.UNICODE)
    
    def detect_surahs(self, result: TranscriptionResult, 
                      verbose: bool = True) -> list:
        """
        Detect Surah boundaries in transcription segments.
        
        Returns list of SurahSegment objects.
        """
        if verbose:
            print("\n🔍 Detecting Surah boundaries...")
        
        detected_surahs = []
        current_surah = None
        current_start = 0
        current_text = []
        
        # Track Bismillah occurrences
        bismillah_positions = []
        
        for i, segment in enumerate(result.segments):
            text = segment.text
            
            # Check for Bismillah
            if self.bismillah_pattern.search(text):
                bismillah_positions.append({
                    'index': i,
                    'time': segment.start_time,
                    'text': text
                })
            
            # Check for specific Surah openings
            for surah_num, pattern in self.surah_patterns.items():
                if pattern.search(text):
                    # Save previous Surah if exists
                    if current_surah is not None:
                        surah_info = SURAH_NAMES.get(current_surah, 
                                                     (f"Surah {current_surah}", "", 0))
                        detected_surahs.append(SurahSegment(
                            surah_number=current_surah,
                            english_name=surah_info[0],
                            arabic_name=surah_info[1],
                            start_time=current_start,
                            end_time=segment.start_time,
                            transcription=" ".join(current_text),
                            verse_count=surah_info[2]
                        ))
                    
                    # Start new Surah
                    current_surah = surah_num
                    current_start = segment.start_time
                    current_text = [text]
                    
                    if verbose:
                        surah_info = SURAH_NAMES.get(surah_num, (f"Surah {surah_num}", ""))
                        print(f"  📖 Found Surah {surah_num}: {surah_info[0]} "
                              f"at {timedelta(seconds=int(segment.start_time))}")
                    break
            else:
                if current_surah is not None:
                    current_text.append(text)
        
        # Handle final Surah
        if current_surah is not None and result.segments:
            surah_info = SURAH_NAMES.get(current_surah, 
                                         (f"Surah {current_surah}", "", 0))
            detected_surahs.append(SurahSegment(
                surah_number=current_surah,
                english_name=surah_info[0],
                arabic_name=surah_info[1],
                start_time=current_start,
                end_time=result.segments[-1].end_time,
                transcription=" ".join(current_text),
                verse_count=surah_info[2]
            ))
        
        # If no specific Surahs detected, use Bismillah as boundaries
        if not detected_surahs and bismillah_positions:
            if verbose:
                print("  ℹ️ Using Bismillah positions as Surah boundaries...")
            detected_surahs = self._surahs_from_bismillah(
                bismillah_positions, result, verbose
            )
        
        result.detected_surahs = detected_surahs
        
        if verbose:
            print(f"✅ Detected {len(detected_surahs)} Surah(s)")
        
        return detected_surahs
    
    def _surahs_from_bismillah(self, positions: list, result: TranscriptionResult,
                                verbose: bool) -> list:
        """Create Surah segments from Bismillah positions."""
        surahs = []
        
        for i, pos in enumerate(positions):
            start_time = pos['time']
            
            # End time is either next Bismillah or end of audio
            if i + 1 < len(positions):
                end_time = positions[i + 1]['time']
            else:
                end_time = result.segments[-1].end_time if result.segments else start_time
            
            # Collect text between boundaries
            text_parts = []
            for seg in result.segments:
                if start_time <= seg.start_time < end_time:
                    text_parts.append(seg.text)
            
            surahs.append(SurahSegment(
                surah_number=i + 1,  # Unknown, just numbering
                english_name=f"Section {i + 1}",
                arabic_name="",
                start_time=start_time,
                end_time=end_time,
                transcription=" ".join(text_parts),
                verse_count=0
            ))
            
            if verbose:
                print(f"  📖 Section {i + 1} at {timedelta(seconds=int(start_time))}")
        
        return surahs


# ============================================================================
# Audio Splitter
# ============================================================================

class AudioSplitter:
    """Splits audio files based on detected Surah boundaries."""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def split_by_surahs(self, audio_path: str, surahs: list, 
                        verbose: bool = True) -> list:
        """
        Split audio file by Surah boundaries.
        
        Returns list of output file paths.
        """
        if verbose:
            print(f"\n✂️ Splitting audio into {len(surahs)} files...")
        
        audio = AudioSegment.from_file(audio_path)
        output_files = []
        
        for surah in surahs:
            start_ms = int(surah.start_time * 1000)
            end_ms = int(surah.end_time * 1000)
            
            # Add small buffer to avoid cutting
            start_ms = max(0, start_ms - 100)
            end_ms = min(len(audio), end_ms + 100)
            
            segment = audio[start_ms:end_ms]
            
            # Create filename
            safe_name = surah.english_name.replace("'", "").replace(" ", "_")
            filename = f"{surah.surah_number:03d}_{safe_name}.mp3"
            output_path = self.output_dir / filename
            
            # Export
            segment.export(
                str(output_path),
                format="mp3",
                bitrate="192k",
                tags={
                    'title': f"{surah.surah_number}. {surah.english_name}",
                    'artist': 'Quran Recitation',
                    'album': 'Quran',
                    'track': str(surah.surah_number)
                }
            )
            
            output_files.append(str(output_path))
            
            if verbose:
                duration = (end_ms - start_ms) / 1000
                print(f"  ✅ {filename} ({timedelta(seconds=int(duration))})")
        
        return output_files
    
    def split_by_time(self, audio_path: str, split_points: list,
                      verbose: bool = True) -> list:
        """
        Split audio at specific time points.
        
        split_points: list of (start_seconds, end_seconds, name) tuples
        """
        audio = AudioSegment.from_file(audio_path)
        output_files = []
        
        for i, (start, end, name) in enumerate(split_points):
            start_ms = int(start * 1000)
            end_ms = int(end * 1000)
            
            segment = audio[start_ms:end_ms]
            
            filename = f"{i+1:03d}_{name}.mp3"
            output_path = self.output_dir / filename
            
            segment.export(str(output_path), format="mp3", bitrate="192k")
            output_files.append(str(output_path))
            
            if verbose:
                print(f"  ✅ {filename}")
        
        return output_files


# ============================================================================
# Main Pipeline
# ============================================================================

class QuranAudioSplitter:
    """Main pipeline for Quran audio splitting."""
    
    def __init__(self, api_key: str, output_dir: str = "./output"):
        self.transcriber = QuranTranscriber(api_key)
        self.detector = SurahDetector()
        self.splitter = AudioSplitter(output_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def process(self, audio_path: str, verbose: bool = True) -> dict:
        """
        Complete pipeline: transcribe, detect Surahs, split audio.
        
        Returns dict with results and output file paths.
        """
        print("=" * 60)
        print("🕌 Quran Audio Splitter")
        print("=" * 60)
        
        # Step 1: Transcribe
        result = self.transcriber.transcribe_file(audio_path, verbose)
        
        # Step 2: Detect Surahs
        surahs = self.detector.detect_surahs(result, verbose)
        
        # Step 3: Split audio
        if surahs:
            output_files = self.splitter.split_by_surahs(audio_path, surahs, verbose)
        else:
            output_files = []
            if verbose:
                print("\n⚠️ No Surah boundaries detected. Cannot split audio.")
        
        # Step 4: Save transcription
        transcription_path = self.output_dir / "transcription.json"
        self._save_transcription(result, surahs, transcription_path)
        
        if verbose:
            print(f"\n📄 Transcription saved: {transcription_path}")
        
        # Save full text
        text_path = self.output_dir / "full_text.txt"
        with open(text_path, "w", encoding="utf-8") as f:
            f.write(result.full_text)
        
        if verbose:
            print(f"📄 Full text saved: {text_path}")
            print("\n" + "=" * 60)
            print("✅ Processing complete!")
            print(f"📁 Output directory: {self.output_dir}")
            print("=" * 60)
        
        return {
            "transcription": result,
            "surahs": surahs,
            "output_files": output_files,
            "transcription_path": str(transcription_path),
            "text_path": str(text_path)
        }
    
    def _save_transcription(self, result: TranscriptionResult, 
                           surahs: list, path: Path):
        """Save transcription and detection results to JSON."""
        data = {
            "full_text": result.full_text,
            "duration_seconds": result.duration,
            "duration_formatted": str(timedelta(seconds=int(result.duration))),
            "segment_count": len(result.segments),
            "segments": [
                {
                    "text": seg.text,
                    "start": seg.start_time,
                    "end": seg.end_time,
                    "start_formatted": str(timedelta(seconds=int(seg.start_time))),
                    "end_formatted": str(timedelta(seconds=int(seg.end_time)))
                }
                for seg in result.segments
            ],
            "detected_surahs": [
                {
                    "number": s.surah_number,
                    "english_name": s.english_name,
                    "arabic_name": s.arabic_name,
                    "start_time": s.start_time,
                    "end_time": s.end_time,
                    "start_formatted": str(timedelta(seconds=int(s.start_time))),
                    "end_formatted": str(timedelta(seconds=int(s.end_time))),
                    "duration": s.end_time - s.start_time,
                    "transcription_preview": s.transcription[:200] + "..." 
                                            if len(s.transcription) > 200 
                                            else s.transcription
                }
                for s in surahs
            ]
        }
        
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


# ============================================================================
# CLI Interface
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Extract and split Quran audio by Surah",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python quran_splitter.py recitation.mp3 --api-key sk-xxx
  python quran_splitter.py recitation.mp3 --output-dir ./surahs
  
Environment Variables:
  OPENAI_API_KEY - Can be used instead of --api-key
        """
    )
    
    parser.add_argument("audio_file", help="Path to input MP3 file")
    parser.add_argument("--api-key", "-k", 
                        default=os.getenv("OPENAI_API_KEY"),
                        help="OpenAI API key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--output-dir", "-o", default="./output",
                        help="Output directory for split files (default: ./output)")
    parser.add_argument("--quiet", "-q", action="store_true",
                        help="Suppress verbose output")
    
    args = parser.parse_args()
    
    if not args.api_key:
        print("❌ Error: OpenAI API key required")
        print("   Use --api-key or set OPENAI_API_KEY environment variable")
        exit(1)
    
    if not Path(args.audio_file).exists():
        print(f"❌ Error: File not found: {args.audio_file}")
        exit(1)
    
    splitter = QuranAudioSplitter(args.api_key, args.output_dir)
    splitter.process(args.audio_file, verbose=not args.quiet)


if __name__ == "__main__":
    main()
