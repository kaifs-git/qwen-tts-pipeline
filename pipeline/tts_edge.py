"""
Edge-TTS as a Pipecat TTSService.

Yields TTSStartedFrame → TTSAudioRawFrame chunks (24kHz mono s16le) → TTSStoppedFrame.

Streams MP3 chunks from edge_tts progressively: a miniaudio decoder runs in a
background thread and emits 20ms PCM frames as soon as the first MP3 frames
arrive, reducing TTFC from ~1.8s (full-buffer) to ~300-600ms (first network
chunk + decode time).

This is the local stand-in for the eventual megakernel TTS service. The class
signature (run_tts AsyncGenerator[Frame, None]) is what MegakernelTTSService
reuses for Phase B/C.
"""

import asyncio
import concurrent.futures
import queue
from dataclasses import dataclass
from typing import AsyncGenerator, Optional, Union

import edge_tts
import miniaudio
from loguru import logger

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
)
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService

TARGET_SAMPLE_RATE = 24000
TARGET_CHANNELS = 1
FRAMES_PER_READ = 480  # 20ms @ 24kHz

# One shared pool keeps thread count bounded across concurrent utterances.
_THREAD_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="edge-tts-dec"
)


class _Mp3StreamSource(miniaudio.StreamableSource):
    """Thread-safe FIFO bridge: async edge-tts MP3 chunks → sync miniaudio read()."""

    def __init__(self) -> None:
        self._q: queue.Queue[Optional[bytes]] = queue.Queue()
        self._buf = bytearray()

    def feed(self, data: bytes) -> None:
        self._q.put(data)

    def close(self) -> None:
        self._q.put(None)  # EOF sentinel — unblocks any pending read()

    def read(self, num_bytes: int) -> bytes:
        while len(self._buf) < num_bytes:
            chunk = self._q.get()  # blocks until MP3 data or EOF arrives
            if chunk is None:
                break
            self._buf.extend(chunk)
        out = bytes(self._buf[:num_bytes])
        del self._buf[:num_bytes]
        return out


@dataclass
class EdgeTTSSettings(TTSSettings):
    """edge-tts doesn't expose model or language as runtime knobs — only voice."""

    pass


class EdgeTTSService(TTSService):
    """Microsoft Edge neural TTS over the edge-tts streaming endpoint."""

    Settings = EdgeTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        voice: str = "en-US-AriaNeural",
        sample_rate: Optional[int] = TARGET_SAMPLE_RATE,
        settings: Optional[Settings] = None,
        **kwargs,
    ):
        default_settings = self.Settings(
            model=None,
            voice=voice,
            language=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            push_stop_frames=True,
            push_start_frame=True,
            settings=default_settings,
            **kwargs,
        )
        self._voice = default_settings.voice

    def can_generate_metrics(self) -> bool:
        return True

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        if not text.strip():
            return

        logger.debug(f"EdgeTTS run_tts ctx={context_id} text={text!r}")
        await self.start_ttfb_metrics()

        loop = asyncio.get_event_loop()
        source = _Mp3StreamSource()
        # Unbounded queue: decode thread is always faster than playback.
        pcm_queue: asyncio.Queue[Union[bytes, Exception, None]] = asyncio.Queue()

        def _decode_worker() -> None:
            """Runs in thread pool: decode MP3 stream → push 20ms PCM chunks."""
            try:
                gen = miniaudio.stream_any(
                    source,
                    source_format=miniaudio.FileFormat.MP3,
                    output_format=miniaudio.SampleFormat.SIGNED16,
                    nchannels=TARGET_CHANNELS,
                    sample_rate=TARGET_SAMPLE_RATE,
                    frames_to_read=FRAMES_PER_READ,
                )
                for samples in gen:
                    loop.call_soon_threadsafe(pcm_queue.put_nowait, bytes(samples))
            except Exception as exc:
                loop.call_soon_threadsafe(pcm_queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(pcm_queue.put_nowait, None)

        decode_fut = loop.run_in_executor(_THREAD_POOL, _decode_worker)

        async def _fetch_mp3() -> None:
            """Async: pull MP3 chunks from edge-tts and feed into source."""
            try:
                communicate = edge_tts.Communicate(text, self._voice)
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        source.feed(chunk["data"])
            finally:
                source.close()

        fetch_task = asyncio.ensure_future(_fetch_mp3())

        first_chunk = True
        try:
            while True:
                item = await pcm_queue.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                if first_chunk:
                    await self.stop_ttfb_metrics()
                    first_chunk = False
                yield TTSAudioRawFrame(
                    audio=item,
                    sample_rate=TARGET_SAMPLE_RATE,
                    num_channels=TARGET_CHANNELS,
                )
        except Exception as e:
            logger.exception(f"EdgeTTS error: {e}")
            source.close()
            yield ErrorFrame(f"edge-tts: {e}")
        finally:
            if not fetch_task.done():
                fetch_task.cancel()
            try:
                await fetch_task
            except asyncio.CancelledError:
                pass
            await decode_fut

        if first_chunk:
            logger.warning("EdgeTTS got no audio")
            yield ErrorFrame("edge-tts returned no audio")
