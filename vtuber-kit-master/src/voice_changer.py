"""
Simple real-time voice changer for vtuber-kit.
Uses sounddevice for audio I/O and numpy for effects.
Install: pip install sounddevice numpy
"""

import numpy as np
import threading

MODES = {
    0: '正常',
    1: '萝莉',
    2: '大叔',
    3: '惊悚',
    4: '搞怪',
    5: '电音',
    6: '回声',
    7: '颤音',
}


class VoiceChanger:
    """Real-time voice effects processor."""

    def __init__(self, samplerate=44100, blocksize=512):
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.mode = 0
        self.stream = None

        # Ring buffer for pitch-shift / vibrato (2 seconds)
        self._buf_len = samplerate * 2
        self._ps_buf = np.zeros(self._buf_len, dtype=np.float32)
        self._ps_w = 0
        self._ps_r = 0.0

        # Delay line for echo (0.5 seconds)
        self._echo_len = int(samplerate * 0.5)
        self._echo_buf = np.zeros(self._echo_len, dtype=np.float32)
        self._echo_pos = 0

        # Phase accumulator for vibrato / ring-mod
        self._phase = 0.0

        self._lock = threading.Lock()

    def set_mode(self, mode):
        with self._lock:
            self.mode = int(mode)

    def start(self):
        import sounddevice as sd

        self._reset_buffers()

        def callback(indata, outdata, frames, time, status):
            if status:
                print(f'Audio status: {status}')

            with self._lock:
                mode = self.mode

            audio = indata[:, 0].copy()

            if mode == 0:
                result = audio
            elif mode == 1:
                result = self._pitch_shift(audio, 1.45)
            elif mode == 2:
                result = self._pitch_shift(audio, 0.60)
            elif mode == 3:
                result = self._horror(audio)
            elif mode == 4:
                result = self._funny(audio)
            elif mode == 5:
                result = self._robot(audio)
            elif mode == 6:
                result = self._echo(audio)
            elif mode == 7:
                result = self._vibrato(audio)
            else:
                result = audio

            result = np.clip(result, -1.0, 1.0)
            outdata[:, 0] = result

        self.stream = sd.Stream(
            samplerate=self.samplerate,
            blocksize=self.blocksize,
            channels=1,
            callback=callback,
            dtype='float32',
        )
        self.stream.start()

    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def _reset_buffers(self):
        self._ps_buf.fill(0)
        self._ps_w = 0
        self._ps_r = 0.0
        self._echo_buf.fill(0)
        self._echo_pos = 0
        self._phase = 0.0

    def _pitch_shift(self, audio, rate):
        """Pitch shift by reading ring buffer at modified speed."""
        # Write input to ring buffer
        for s in audio:
            self._ps_buf[self._ps_w] = s
            self._ps_w = (self._ps_w + 1) % self._buf_len

        # Read at modified rate with linear interpolation
        result = np.empty_like(audio)
        for i in range(len(audio)):
            self._ps_r %= self._buf_len
            idx = int(self._ps_r)
            frac = self._ps_r - idx
            nxt = (idx + 1) % self._buf_len
            result[i] = (
                self._ps_buf[idx] * (1.0 - frac)
                + self._ps_buf[nxt] * frac
            )
            self._ps_r += rate

        # Prevent buffer over/under-run
        fill = (self._ps_w - self._ps_r) % self._buf_len
        if fill > self._buf_len * 0.8:
            self._ps_r = (self._ps_w - int(self._buf_len * 0.4)) % self._buf_len
        elif fill < self._buf_len * 0.15:
            self._ps_r = (self._ps_w - int(self._buf_len * 0.6)) % self._buf_len

        return result

    def _horror(self, audio):
        """Heavy soft-clipping distortion."""
        return np.tanh(audio * 4.0) * 0.7

    def _funny(self, audio):
        """Ring modulation for alien/squeaky voice."""
        t = np.arange(len(audio)) / self.samplerate + self._phase
        self._phase += len(audio) / self.samplerate
        carrier = np.sin(2.0 * np.pi * 350.0 * t)
        return audio * carrier * 1.3

    def _robot(self, audio):
        """Amplitude quantization (bit-crush) for robotic voice."""
        steps = 12
        return np.round(audio * steps) / steps * 1.1

    def _echo(self, audio):
        """Delay-line echo with feedback."""
        result = np.empty_like(audio)
        for i, s in enumerate(audio):
            echo_s = self._echo_buf[self._echo_pos]
            result[i] = s * 0.65 + echo_s * 0.35
            self._echo_buf[self._echo_pos] = s + echo_s * 0.35
            self._echo_pos = (self._echo_pos + 1) % self._echo_len
        return result

    def _vibrato(self, audio):
        """Oscillating pitch for vibrato effect."""
        vib_rate = 5.5  # Hz
        vib_amount = 0.006  # rate variation
        t = self._phase
        self._phase += len(audio) / self.samplerate
        rate = 1.0 + vib_amount * np.sin(2.0 * np.pi * vib_rate * t)
        return self._pitch_shift(audio, rate)


# --- Global instance for Qt integration ---
_instance = None


def start_voice(mode=0):
    global _instance
    if _instance is not None:
        _instance.stop()
    _instance = VoiceChanger()
    _instance.set_mode(mode)
    _instance.start()


def stop_voice():
    global _instance
    if _instance:
        _instance.stop()
        _instance = None


def set_voice_mode(mode):
    if _instance:
        _instance.set_mode(mode)