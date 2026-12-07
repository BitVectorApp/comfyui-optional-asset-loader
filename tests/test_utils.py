"""Tests for utility functions in comfyui-optional-asset-loader."""

import os
import tempfile
import wave
import numpy as np
import pytest
from PIL import Image

from utils import (
    _load_audio_with_wave,
    create_blank_audio,
    create_blank_image_tensor,
    create_blank_mask_tensor,
    is_fallback_asset,
    load_audio_to_tensor,
    load_image_to_tensor,
    parse_fallback_patterns,
    resolve_file_path,
)


def test_parse_fallback_patterns():
    patterns = parse_fallback_patterns("blank_start.png, NONE, Null , *empty*")
    assert "blank_start.png" in patterns
    assert "none" in patterns
    assert "null" in patterns
    assert "*empty*" in patterns


def test_is_fallback_asset_defaults():
    # Empty / None
    assert is_fallback_asset(None) is True
    assert is_fallback_asset("") is True
    assert is_fallback_asset("   ") is True
    assert is_fallback_asset("''") is True

    # Built-in fallback tokens
    assert is_fallback_asset("blank_start.png") is True
    assert is_fallback_asset("BLANK_START.PNG") is True
    assert is_fallback_asset("/some/path/to/blank_start.png") is True
    assert is_fallback_asset("blank_start.mp4") is True
    assert is_fallback_asset("none") is True
    assert is_fallback_asset("null") is True
    assert is_fallback_asset("empty") is True

    # Real filenames should not be fallback
    assert is_fallback_asset("my_character.png") is False
    assert is_fallback_asset("video_render_01.mp4") is False
    assert is_fallback_asset("/datapool/user_uploads/cat.jpg") is False


def test_is_fallback_asset_wildcard():
    custom_patterns = "*placeholder*, *dummy*, none"
    assert is_fallback_asset("test_placeholder_image.png", custom_patterns) is True
    assert is_fallback_asset("my_dummy_file.mp4", custom_patterns) is True
    assert is_fallback_asset("real_photo.png", custom_patterns) is False


def test_resolve_file_path_fallback():
    # Fallback paths should immediately return None
    assert resolve_file_path("blank_start.png") is None
    assert resolve_file_path("") is None
    assert resolve_file_path(None) is None


def test_resolve_file_path_real_file():
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(b"dummy")
        tmp_path = tmp.name

    try:
        resolved = resolve_file_path(tmp_path)
        assert resolved == os.path.abspath(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_resolve_file_path_missing_file():
    assert resolve_file_path("non_existent_image_12345.png") is None


def test_blank_image_and_mask_tensors():
    img_black = create_blank_image_tensor(width=128, height=64, color="black", batch_size=2)
    assert img_black.shape == (2, 64, 128, 3)
    assert np.all(np.array(img_black) == 0.0)

    img_white = create_blank_image_tensor(width=64, height=64, color="white", batch_size=1)
    assert img_white.shape == (1, 64, 64, 3)
    assert np.all(np.array(img_white) == 1.0)

    mask = create_blank_mask_tensor(width=128, height=64, batch_size=2)
    assert mask.shape == (2, 64, 128)
    assert np.all(np.array(mask) == 0.0)


def test_load_image_to_tensor_rgb():
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        img = Image.new("RGB", (100, 50), color=(255, 0, 0))
        img.save(tmp.name)
        tmp_path = tmp.name

    try:
        image_tensor, mask_tensor = load_image_to_tensor(tmp_path)
        assert image_tensor.shape == (1, 50, 100, 3)
        assert mask_tensor.shape == (1, 50, 100)
        # Check red pixel normalized: [1.0, 0.0, 0.0]
        np_img = np.array(image_tensor)
        assert np.isclose(np_img[0, 0, 0, 0], 1.0)
        assert np.isclose(np_img[0, 0, 0, 1], 0.0)
        assert np.isclose(np_img[0, 0, 0, 2], 0.0)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_load_image_to_tensor_rgba():
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        # 50% transparent image
        img = Image.new("RGBA", (80, 40), color=(0, 255, 0, 128))
        img.save(tmp.name)
        tmp_path = tmp.name

    try:
        image_tensor, mask_tensor = load_image_to_tensor(tmp_path)
        assert image_tensor.shape == (1, 40, 80, 3)
        assert mask_tensor.shape == (1, 40, 80)
        # ComfyUI mask: 1.0 - alpha/255 -> 1.0 - ~0.5 = ~0.5
        np_mask = np.array(mask_tensor)
        assert np.isclose(np_mask[0, 0, 0], 1.0 - (128 / 255.0), atol=0.02)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _write_test_wav(path: str, samples: np.ndarray, sample_rate: int = 16000, sampwidth: int = 2):
    """Write a PCM WAV file for testing. samples shape: [samples, channels]."""
    channels = 1 if samples.ndim == 1 else samples.shape[1]
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())


def test_is_fallback_asset_audio_defaults():
    assert is_fallback_asset("blank_start.wav") is True
    assert is_fallback_asset("BLANK_START.MP3") is True
    assert is_fallback_asset("/path/to/blank_start.wav") is True
    assert is_fallback_asset("voice_clip.wav") is False


def test_create_blank_audio():
    audio = create_blank_audio(duration=1.5, sample_rate=16000, channels=2)
    assert audio["sample_rate"] == 16000
    wf = audio["waveform"]
    assert wf.shape == (1, 2, 24000)
    assert np.all(np.array(wf) == 0.0)

    mono = create_blank_audio(duration=0.5, sample_rate=8000, channels=1)
    assert mono["sample_rate"] == 8000
    assert mono["waveform"].shape == (1, 1, 4000)


def test_load_audio_to_tensor_stereo_16bit():
    sr = 16000
    # 1 second stereo: left channel +0.5, right channel -0.25
    left = np.full(sr, 16384, dtype="<i2")
    right = np.full(sr, -8192, dtype="<i2")
    stereo = np.stack([left, right], axis=-1)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        _write_test_wav(tmp_path, stereo, sample_rate=sr, sampwidth=2)
        audio_dict, sample_rate, duration = load_audio_to_tensor(tmp_path)
        assert sample_rate == sr
        assert audio_dict["sample_rate"] == sr
        assert np.isclose(duration, 1.0)
        wf = np.array(audio_dict["waveform"])
        assert wf.shape == (1, 2, sr)
        assert wf.dtype == np.float32
        assert np.allclose(wf[0, 0, :], 0.5, atol=1e-4)
        assert np.allclose(wf[0, 1, :], -0.25, atol=1e-4)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_load_audio_to_tensor_slicing():
    sr = 1000
    # 2 seconds mono ramp from 0 to 1999 (in int16)
    ramp = np.arange(2000, dtype="<i2")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        _write_test_wav(tmp_path, ramp, sample_rate=sr, sampwidth=2)

        # start_time=0.5, max_duration=1.0 -> samples 500..1499
        audio_dict, sample_rate, duration = load_audio_to_tensor(
            tmp_path, start_time=0.5, max_duration=1.0
        )
        assert sample_rate == sr
        assert np.isclose(duration, 1.0)
        wf = np.array(audio_dict["waveform"])
        assert wf.shape == (1, 1, 1000)
        assert np.isclose(wf[0, 0, 0], 500 / 32768.0, atol=1e-5)
        assert np.isclose(wf[0, 0, -1], 1499 / 32768.0, atol=1e-5)

        # trim_last_seconds=0.5 -> samples 1500..1999
        audio_dict_trim, _, dur_trim = load_audio_to_tensor(tmp_path, trim_last_seconds=0.5)
        assert np.isclose(dur_trim, 0.5)
        wf_trim = np.array(audio_dict_trim["waveform"])
        assert wf_trim.shape == (1, 1, 500)
        assert np.isclose(wf_trim[0, 0, 0], 1500 / 32768.0, atol=1e-5)

        # start_time past end raises ValueError
        with pytest.raises(ValueError):
            load_audio_to_tensor(tmp_path, start_time=5.0)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_load_audio_with_wave_24bit():
    sr = 8000
    # 24-bit signed little-endian samples: 0, +max (8388607), -min (-8388608)
    raw = bytes([0x00, 0x00, 0x00, 0xFF, 0xFF, 0x7F, 0x00, 0x00, 0x80])
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        with wave.open(tmp_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(3)
            wf.setframerate(sr)
            wf.writeframes(raw)

        arr, loaded_sr = _load_audio_with_wave(tmp_path)
        assert loaded_sr == sr
        assert arr.shape == (1, 3)
        assert np.isclose(arr[0, 0], 0.0)
        assert np.isclose(arr[0, 1], 1.0, atol=1e-6)
        assert np.isclose(arr[0, 2], -1.0, atol=1e-6)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_load_audio_to_tensor_corrupt_file():
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(b"not a valid audio file")
        tmp_path = tmp.name

    try:
        with pytest.raises(RuntimeError):
            load_audio_to_tensor(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
