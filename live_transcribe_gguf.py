# /// script
# requires-python = ">=3.11,<3.14"  # PyAudio has no Windows wheels for 3.14 yet
# dependencies = ["huggingface-hub", "numpy", "pyaudio>=0.2.14", "transcribe-cpp>=0.6,<0.7"]
# ///
"""Live microphone transcription with a quantized GGUF build of Cohere Transcribe 2 Nano.

    uv run live_transcribe_gguf.py [--language it] [--quant Q4_K_M]

Works like live_transcribe.py, which must be in the same folder, but runs the
model on the CPU with transcribe.cpp instead of PyTorch.
"""

import os

import numpy as np

from live_transcribe import MAX_THREADS, make_parser, run

REPO = "handy-computer/cohere-transcribe-2.0-nano-gguf"
QUANTS = ["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]
DEFAULT_QUANT = "Q4_K_M"  # fastest in benchmark.py


class GgufTranscriber:
    def __init__(
        self,
        language: str | None,
        quant: str = DEFAULT_QUANT,
        threads: int = MAX_THREADS,
    ):
        import transcribe_cpp
        from huggingface_hub import hf_hub_download

        transcribe_cpp.set_log_callback(None)
        self.language = language
        path = hf_hub_download(REPO, f"cohere-transcribe-2.0-nano-{quant}.gguf")
        self.model = transcribe_cpp.Model(path, backend="cpu")
        self.session = self.model.session(n_threads=min(threads, os.cpu_count() or 1))

    def transcribe(self, chunks: list[np.ndarray]) -> str:
        audio = np.concatenate(chunks).astype(np.float32) / 32768
        result = self.session.run(audio, language=self.language, timestamps="none")
        return result.text.strip()


if __name__ == "__main__":
    parser = make_parser()
    parser.add_argument(
        "--quant",
        choices=QUANTS,
        default=DEFAULT_QUANT,
        help="quantization level (default: %(default)s)",
    )
    args = parser.parse_args()
    run(lambda: GgufTranscriber(args.language, args.quant))
