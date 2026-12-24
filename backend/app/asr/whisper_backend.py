"""调用 faster-whisper 对连续音频块做转录或翻译。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from faster_whisper import WhisperModel

from app.audio.chunks import SpeechSegment

ProgressCallback = Callable[[int, int], None]

# 长字幕后处理断句阈值（参考 Issue #85：不硬砍解码上下文，靠词级时间戳智能切分）
MAX_SEGMENT_DURATION_S = 8.0
MAX_SEGMENT_CHARS = 32
PAUSE_BREAK_S = 0.30
MIN_SENTENCE_BREAK_S = 2.0
MIN_SENTENCE_BREAK_CHARS = 10
_SENTENCE_END_CHARS = frozenset("。！？!?")
_SOFT_BREAK_CHARS = frozenset("、，,…；;")


@dataclass(frozen=True)
class RecognizedSpan:
    start_ms: int
    end_ms: int
    text: str


@dataclass(frozen=True)
class RecognitionResult:
    spans: list[RecognizedSpan]
    duration_after_vad_ms: int


def recognize_chunks(
    model: WhisperModel,
    samples: np.ndarray,
    chunks: list[SpeechSegment],
    *,
    language: str = "ja",
    task: str = "transcribe",
    beam_size: int = 5,
    on_progress: ProgressCallback | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> RecognitionResult:
    """逐块识别并把块内秒级时间戳换算为全局毫秒。"""

    if task not in {"transcribe", "translate"}:
        raise ValueError("task 仅支持 transcribe 或 translate。")
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError("ASR 输入必须是一维单声道采样。")
    spans: list[RecognizedSpan] = []
    total_chunks = len(chunks)
    for index, chunk in enumerate(chunks):
        if check_cancelled is not None:
            check_cancelled()
        start_sample = round(chunk.start_ms * 16000 / 1000)
        end_sample = round(chunk.end_ms * 16000 / 1000)
        clip = np.ascontiguousarray(audio[start_sample:end_sample], dtype=np.float32)
        if clip.size == 0:
            continue
        for raw_start, raw_end, text in _recognize_clip(
            model,
            clip,
            language=language,
            task=task,
            beam_size=beam_size,
            check_cancelled=check_cancelled,
        ):
            start_ms = max(chunk.start_ms, chunk.start_ms + round(raw_start * 1000))
            end_ms = min(chunk.end_ms, chunk.start_ms + round(raw_end * 1000))
            if end_ms > start_ms:
                spans.append(RecognizedSpan(start_ms=start_ms, end_ms=end_ms, text=text))
        if on_progress is not None:
            on_progress(index + 1, total_chunks)
    return RecognitionResult(
        spans=spans,
        duration_after_vad_ms=sum(chunk.duration_ms for chunk in chunks),
    )


def translate_spans(
    model: WhisperModel,
    samples: np.ndarray,
    spans: list[RecognizedSpan],
    *,
    language: str = "ja",
    beam_size: int = 5,
) -> list[str]:
    """用本地翻译模型逐段生成中文译文，顺序与输入一致。"""

    audio = np.asarray(samples, dtype=np.float32)
    translations: list[str] = []
    for span in spans:
        start_sample = round(span.start_ms * 16000 / 1000)
        end_sample = round(span.end_ms * 16000 / 1000)
        clip = np.ascontiguousarray(audio[start_sample:end_sample], dtype=np.float32)
        if clip.size == 0:
            translations.append("")
            continue
        pieces = [
            text
            for _, _, text in _recognize_clip(
                model, clip, language=language, task="translate", beam_size=beam_size
            )
        ]
        translations.append("".join(pieces).strip())
    return translations


def _recognize_clip(
    model: WhisperModel,
    clip: np.ndarray,
    *,
    language: str,
    task: str,
    beam_size: int,
    check_cancelled: Callable[[], None] | None = None,
) -> list[tuple[float, float, str]]:
    use_word_timestamps = task == "transcribe"
    segments, _info = model.transcribe(
        clip,
        language=language,
        task=task,
        beam_size=beam_size,
        condition_on_previous_text=False,
        word_timestamps=use_word_timestamps,
        vad_filter=False,
    )
    recognized: list[tuple[float, float, str]] = []
    for segment in segments:
        if check_cancelled is not None:
            check_cancelled()
        text = segment.text.strip()
        if not text:
            continue
        if use_word_timestamps:
            recognized.extend(_split_segment_if_long(segment, text))
        else:
            recognized.append((segment.start, segment.end, text))
    return recognized


def _split_segment_if_long(segment: Any, text: str) -> list[tuple[float, float, str]]:
    """仅对超长或超字数的转录片段，按词级时间戳做自然断句。"""

    seg_start = float(segment.start)
    seg_end = float(segment.end)
    if (seg_end - seg_start) <= MAX_SEGMENT_DURATION_S and len(text) <= MAX_SEGMENT_CHARS:
        return [(seg_start, seg_end, text)]

    raw_words = getattr(segment, "words", None)
    words = [
        w
        for w in (raw_words or [])
        if getattr(w, "word", "") and hasattr(w, "start") and hasattr(w, "end")
    ]
    if not words:
        return [(seg_start, seg_end, text)]

    results: list[tuple[float, float, str]] = []
    buf: list[Any] = []
    last_pause_idx = -1
    last_soft_idx = -1

    def emit(items: list[Any]) -> None:
        piece_text = "".join(str(w.word) for w in items).strip()
        if not piece_text:
            return
        start = max(seg_start, float(items[0].start))
        end = min(seg_end, float(items[-1].end))
        if end <= start:
            end = min(seg_end, start + 0.05)
        if end > start:
            results.append((start, end, piece_text))

    for word in words:
        if buf:
            gap = float(word.start) - float(buf[-1].end)
            if gap >= PAUSE_BREAK_S:
                last_pause_idx = len(buf) - 1
                buf_dur = float(buf[-1].end) - float(buf[0].start)
                buf_len = len("".join(str(w.word) for w in buf).strip())
                if buf_dur >= 3.5 or buf_len >= 16:
                    emit(buf)
                    buf = []
                    last_pause_idx = -1
                    last_soft_idx = -1

        buf.append(word)
        token = str(word.word).strip()
        cur_dur = float(buf[-1].end) - float(buf[0].start)
        cur_len = len("".join(str(w.word) for w in buf).strip())

        if token and token[-1] in _SENTENCE_END_CHARS:
            last_soft_idx = len(buf) - 1
            if cur_dur >= MIN_SENTENCE_BREAK_S or cur_len >= MIN_SENTENCE_BREAK_CHARS:
                emit(buf)
                buf = []
                last_pause_idx = -1
                last_soft_idx = -1
                continue
        elif token and token[-1] in _SOFT_BREAK_CHARS:
            last_soft_idx = len(buf) - 1

        if cur_dur >= MAX_SEGMENT_DURATION_S or cur_len >= MAX_SEGMENT_CHARS:
            if 0 <= last_pause_idx < len(buf) - 1:
                cut = last_pause_idx + 1
                emit(buf[:cut])
                buf = buf[cut:]
            elif 0 <= last_soft_idx < len(buf) - 1:
                cut = last_soft_idx + 1
                emit(buf[:cut])
                buf = buf[cut:]
            else:
                emit(buf)
                buf = []
            last_pause_idx = -1
            last_soft_idx = -1

    if buf:
        emit(buf)
    return results or [(seg_start, seg_end, text)]
