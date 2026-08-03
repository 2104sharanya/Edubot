"""
Audio processing module for voice-to-text (STT) and text-to-voice (TTS) capabilities.

STT: OpenAI Whisper (local processing)
TTS: Google TTS (gTTS) - natural sounding, requires internet
"""

import io
import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class WhisperSTT:
    """
    Singleton class for OpenAI Whisper speech-to-text.
    Uses lazy model loading to avoid reloading on each transcription.
    """
    _instance = None
    _model = None
    _model_size = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load_model(self, model_size: str = "base") -> None:
        """
        Load Whisper model if not already loaded or if size changed.

        Args:
            model_size: One of 'tiny', 'base', 'small', 'medium'
        """
        if self._model is not None and self._model_size == model_size:
            return

        try:
            # Workaround for coverage/whisper conflict
            import sys
            coverage_modules = [k for k in sys.modules.keys() if k.startswith('coverage')]
            for mod in coverage_modules:
                sys.modules.pop(mod, None)

            import whisper
            logger.info(f"Loading Whisper model: {model_size}")
            self._model = whisper.load_model(model_size)
            self._model_size = model_size
            logger.info(f"Whisper model '{model_size}' loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise

    def transcribe(
        self,
        audio_bytes: bytes,
        model_size: str = "base",
        language: Optional[str] = None
    ) -> str:
        """
        Transcribe audio bytes to text.

        Args:
            audio_bytes: Raw audio data
            model_size: Whisper model size
            language: Optional language code (e.g., 'en', 'es')

        Returns:
            Transcribed text string
        """
        import tempfile
        import os

        self.load_model(model_size)

        # Convert audio bytes to a format Whisper can process
        # Save to temp file (Whisper expects file path)
        audio_file = None
        try:
            # Try to convert using pydub for format compatibility
            from pydub import AudioSegment

            # Load audio from bytes (auto-detect format)
            audio = AudioSegment.from_file(io.BytesIO(audio_bytes))

            # Export as WAV for Whisper
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                audio_file = f.name
                audio.export(f.name, format="wav")

            # Transcribe
            options = {}
            if language:
                options["language"] = language

            result = self._model.transcribe(audio_file, **options)
            return result.get("text", "").strip()

        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise
        finally:
            # Clean up temp file
            if audio_file and os.path.exists(audio_file):
                try:
                    os.remove(audio_file)
                except Exception:
                    pass


class GoogleTTS:
    """
    Text-to-speech using Google TTS (gTTS).
    Requires internet connection.
    """

    # Supported languages
    LANGUAGES = {
        "en": "English",
        "es": "Spanish",
        "fr": "French",
        "de": "German",
        "it": "Italian",
        "pt": "Portuguese",
        "nl": "Dutch",
        "pl": "Polish",
        "ru": "Russian",
        "ja": "Japanese",
        "ko": "Korean",
        "zh-CN": "Chinese (Simplified)",
    }

    @staticmethod
    def preprocess_text(text: str) -> str:
        """
        Clean text for TTS by removing markdown and code blocks.

        Args:
            text: Raw text potentially containing markdown

        Returns:
            Cleaned text suitable for speech
        """
        if not text:
            return ""

        # Remove code blocks (```...```)
        text = re.sub(r"```[\s\S]*?```", " code block omitted ", text)

        # Remove inline code (`...`)
        text = re.sub(r"`[^`]+`", "", text)

        # Remove markdown headers (# ## ### etc)
        text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)

        # Remove bold/italic markers
        text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)  # **bold**
        text = re.sub(r"\*([^*]+)\*", r"\1", text)      # *italic*
        text = re.sub(r"__([^_]+)__", r"\1", text)      # __bold__
        text = re.sub(r"_([^_]+)_", r"\1", text)        # _italic_

        # Remove markdown links [text](url) -> text
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

        # Remove bullet points
        text = re.sub(r"^[\s]*[-*+]\s+", "", text, flags=re.MULTILINE)

        # Remove numbered lists prefix
        text = re.sub(r"^[\s]*\d+\.\s+", "", text, flags=re.MULTILINE)

        # Remove table separators
        text = re.sub(r"\|[-:]+\|", "", text)
        text = re.sub(r"\|", " ", text)

        # Collapse multiple spaces/newlines
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    @staticmethod
    def generate(text: str, language: str = "en") -> bytes:
        """
        Generate speech audio from text.

        Args:
            text: Text to convert to speech
            language: Language code (e.g., 'en', 'es')

        Returns:
            MP3 audio bytes
        """
        from gtts import gTTS

        # Preprocess text
        clean_text = GoogleTTS.preprocess_text(text)

        if not clean_text:
            raise ValueError("No text to convert after preprocessing")

        # Truncate very long text (gTTS has limits)
        max_chars = 5000
        if len(clean_text) > max_chars:
            clean_text = clean_text[:max_chars] + "... text truncated for audio."

        try:
            tts = gTTS(text=clean_text, lang=language, slow=False)

            # Write to bytes buffer
            audio_buffer = io.BytesIO()
            tts.write_to_fp(audio_buffer)
            audio_buffer.seek(0)

            return audio_buffer.read()

        except Exception as e:
            logger.error(f"TTS generation failed: {e}")
            raise


class AudioStateManager:
    """
    Manager for audio-related session state in Streamlit.
    """

    @staticmethod
    def init_state(session_state) -> None:
        """
        Initialize audio-related session state keys with defaults.

        Args:
            session_state: Streamlit session_state object
        """
        defaults = {
            "audio_tts_enabled": False,
            "audio_tts_autoplay": False,
            "audio_tts_language": "en",
            "audio_stt_model": "base",
            "audio_cache": {},  # msg_timestamp -> audio_bytes
            "last_audio_hash": None,  # Track processed audio to avoid reprocessing
        }

        for key, default in defaults.items():
            if key not in session_state:
                session_state[key] = default

    @staticmethod
    def get_cached_audio(session_state, msg_ts: str) -> Optional[bytes]:
        """
        Retrieve cached audio for a message.

        Args:
            session_state: Streamlit session_state
            msg_ts: Message timestamp key

        Returns:
            Cached audio bytes or None
        """
        return session_state.get("audio_cache", {}).get(msg_ts)

    @staticmethod
    def cache_audio(session_state, msg_ts: str, audio_bytes: bytes) -> None:
        """
        Cache audio for a message.

        Args:
            session_state: Streamlit session_state
            msg_ts: Message timestamp key
            audio_bytes: Audio data to cache
        """
        if "audio_cache" not in session_state:
            session_state["audio_cache"] = {}
        session_state["audio_cache"][msg_ts] = audio_bytes

        # Limit cache size (keep last 20 messages)
        if len(session_state["audio_cache"]) > 20:
            keys = list(session_state["audio_cache"].keys())
            for old_key in keys[:-20]:
                del session_state["audio_cache"][old_key]


# Singleton instance
_whisper_stt = WhisperSTT()


def transcribe_audio(
    audio_bytes: bytes,
    model_size: str = "base",
    language: Optional[str] = None
) -> str:
    """
    Convenience function to transcribe audio bytes to text.

    Args:
        audio_bytes: Raw audio data
        model_size: Whisper model size ('tiny', 'base', 'small', 'medium')
        language: Optional language code

    Returns:
        Transcribed text
    """
    return _whisper_stt.transcribe(audio_bytes, model_size, language)


def text_to_speech(text: str, language: str = "en") -> bytes:
    """
    Convenience function to convert text to speech.

    Args:
        text: Text to convert
        language: Language code

    Returns:
        MP3 audio bytes
    """
    return GoogleTTS.generate(text, language)
