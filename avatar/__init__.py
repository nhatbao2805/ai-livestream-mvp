"""Avatar bridge & streaming TTS client package for MuseTalk 1.5 / LiveTalking."""

from avatar.custom_tts_client import (
    BYTES_PER_FRAME,
    MUSETALK_FPS,
    MUSETALK_SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    AudioBridgeClient,
    VieneuStreamingTTS,
    chunk_pcm16_to_frames,
    pcm16_frame_to_float32,
    validate_wav_16k_mono,
)

__all__ = [
    "AudioBridgeClient",
    "VieneuStreamingTTS",
    "MUSETALK_SAMPLE_RATE",
    "MUSETALK_FPS",
    "SAMPLES_PER_FRAME",
    "BYTES_PER_FRAME",
    "chunk_pcm16_to_frames",
    "pcm16_frame_to_float32",
    "validate_wav_16k_mono",
]
