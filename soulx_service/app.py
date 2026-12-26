"""SoulX-Singer GPU sidecar.

A small FastAPI appliance that wraps the upstream SoulX-Singer SVS model for the
MIT intoned-sentence pipeline. It runs in the upstream SoulX Python 3.10
WSL2/Docker environment — NEVER the backend venv — and imports ``soulxsinger``
from the ``SOULX_HOME`` checkout added to ``sys.path``.

Contract:

    GET  /health         -> {"status": "ok", "model_loaded": bool, "device": str,
                             "control": "melody", "vram_used_mb": float}
    POST /v1/synthesize  -> 24 kHz WAV bytes (``audio/wav``)

The model is loaded **once** at startup (in a background thread) via
``cli.inference.build_model`` (FP16 on CUDA). Inference is serialized with a
single-flight ``threading.Lock``; a concurrent request while one is in flight
receives ``503`` with a ``Retry-After`` header.
"""

from __future__ import annotations

import io
import json
import logging
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("soulx_service")

# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
SOULX_HOME = os.getenv("SOULX_HOME", "").strip()
SOULX_MODEL_PATH = os.getenv("SOULX_MODEL_PATH", "").strip()
SOULX_PROMPTS_DIR = os.getenv("SOULX_PROMPTS_DIR", "").strip()
SOULX_DEVICE = os.getenv("SOULX_DEVICE", "cuda").strip()
SOULX_FP16 = os.getenv("SOULX_FP16", "1").strip().lower() in ("1", "true", "yes", "on")
SOULX_N_STEPS = int(os.getenv("SOULX_N_STEPS", "32"))
DEFAULT_CONTROL = os.getenv("SOULX_CONTROL", "melody").strip()
if DEFAULT_CONTROL not in ("melody", "score"):
    DEFAULT_CONTROL = "melody"

# Derived defaults (override via SOULX_CONFIG_PATH / SOULX_PHONESET_PATH if the
# checkout layout differs).
SOULX_CONFIG_PATH = os.getenv(
    "SOULX_CONFIG_PATH",
    os.path.join(SOULX_HOME, "soulxsinger", "config", "soulxsinger.yaml") if SOULX_HOME else "",
).strip()
SOULX_PHONESET_PATH = os.getenv(
    "SOULX_PHONESET_PATH",
    os.path.join(SOULX_HOME, "soulxsinger", "utils", "phoneme", "phone_set.json") if SOULX_HOME else "",
).strip()

if SOULX_HOME and SOULX_HOME not in sys.path:
    sys.path.insert(0, SOULX_HOME)

# --------------------------------------------------------------------------- #
# Global state
# --------------------------------------------------------------------------- #
_model: Any = None
_processor: Any = None
_model_loaded = False
_model_loaded_error: Optional[str] = None
_device = SOULX_DEVICE
_sample_rate = 24000
_hop_size = 480

# One model, one inference at a time. Held for the whole /v1/synthesize body.
_infer_lock = threading.Lock()

# DataProcessor.process(prompt_meta, prompt_wav) cache, keyed by prompt_id.
_prompt_cache: Dict[str, Any] = {}

ALLOWED_CONTROL = ("melody", "score")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _vram_used_mb() -> float:
    """Return currently allocated CUDA VRAM in MiB, else 0.0."""
    try:
        import torch  # noqa: WPS433

        if _model_loaded and _device.startswith("cuda") and torch.cuda.is_available():
            return round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 1)
    except Exception:  # noqa: BLE001 - non-fatal telemetry
        pass
    return 0.0


def _resolve_prompt_dir(prompt_id: str) -> Path:
    """Resolve a prompt directory under SOULX_PROMPTS_DIR with traversal guard.

    Raises 404 for an unknown prompt_id and 500 for a misconfigured prompts dir.
    """
    if not SOULX_PROMPTS_DIR:
        raise HTTPException(status_code=500, detail="SOULX_PROMPTS_DIR is not set")
    if not prompt_id or prompt_id in (".", ".."):
        raise HTTPException(status_code=404, detail=f"unknown prompt_id: {prompt_id!r}")

    root = Path(SOULX_PROMPTS_DIR).resolve()
    if not root.is_dir():
        raise HTTPException(status_code=500, detail=f"SOULX_PROMPTS_DIR is not a directory: {root}")

    candidate = (root / prompt_id).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        raise HTTPException(status_code=404, detail=f"unknown prompt_id: {prompt_id!r}") from None

    if not (candidate / "prompt.wav").is_file() or not (candidate / "prompt.json").is_file():
        raise HTTPException(status_code=404, detail=f"unknown prompt_id: {prompt_id!r}")
    return candidate


def _load_prompt(prompt_id: str) -> Any:
    """Return (and cache) DataProcessor.process(prompt_meta, prompt_wav)."""
    cached = _prompt_cache.get(prompt_id)
    if cached is not None:
        return cached

    prompt_dir = _resolve_prompt_dir(prompt_id)
    wav_path = prompt_dir / "prompt.wav"
    meta_path = prompt_dir / "prompt.json"

    with open(meta_path, "r", encoding="utf-8") as fh:
        meta_list = json.load(fh)
    if not meta_list:
        raise HTTPException(status_code=500, detail=f"prompt metadata empty: {prompt_id}")

    prompt_meta = meta_list[0]  # first segment is the prompt, like upstream process()
    prompt_data = _processor.process(prompt_meta, str(wav_path))
    _prompt_cache[prompt_id] = prompt_data
    logger.info("Cached prompt data for prompt_id=%s", prompt_id)
    return prompt_data


def _set_seed(seed: int) -> None:
    """Set deterministic torch + numpy seeds for reproducible renders."""
    import torch  # noqa: WPS433

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:  # noqa: BLE001 - best effort only
        pass


def _build_model() -> None:
    """Load the SoulX model once (background thread at startup)."""
    global _model, _processor, _model_loaded, _model_loaded_error, _device, _sample_rate, _hop_size

    try:
        from soulxsinger.utils.file_utils import load_config  # noqa: WPS433
        from soulxsinger.utils.data_processor import DataProcessor  # noqa: WPS433
        from cli.inference import build_model  # noqa: WPS433
    except Exception as exc:  # noqa: BLE001
        _model_loaded_error = f"failed to import soulxsinger (check SOULX_HOME): {exc}"
        logger.error(_model_loaded_error)
        return

    if not SOULX_MODEL_PATH or not os.path.isfile(SOULX_MODEL_PATH):
        _model_loaded_error = f"SOULX_MODEL_PATH missing: {SOULX_MODEL_PATH!r}"
        logger.error(_model_loaded_error)
        return
    if not SOULX_CONFIG_PATH or not os.path.isfile(SOULX_CONFIG_PATH):
        _model_loaded_error = f"SOULX_CONFIG_PATH missing: {SOULX_CONFIG_PATH!r}"
        logger.error(_model_loaded_error)
        return
    if not SOULX_PHONESET_PATH or not os.path.isfile(SOULX_PHONESET_PATH):
        _model_loaded_error = f"SOULX_PHONESET_PATH missing: {SOULX_PHONESET_PATH!r}"
        logger.error(_model_loaded_error)
        return

    try:
        logger.info("Loading SoulX config from %s", SOULX_CONFIG_PATH)
        config = load_config(SOULX_CONFIG_PATH)

        _device = SOULX_DEVICE
        use_fp16 = SOULX_FP16 and _device.startswith("cuda")
        logger.info("Building model (device=%s, fp16=%s)...", _device, use_fp16)
        _model = build_model(
            model_path=SOULX_MODEL_PATH,
            config=config,
            device=_device,
            use_fp16=use_fp16,
        )

        _sample_rate = int(config.audio.sample_rate)
        _hop_size = int(config.audio.hop_size)
        _processor = DataProcessor(
            hop_size=_hop_size,
            sample_rate=_sample_rate,
            phoneset_path=SOULX_PHONESET_PATH,
            device=_device,
        )
        _model_loaded = True
        _model_loaded_error = None
        logger.info("SoulX model loaded (sample_rate=%d, hop_size=%d)", _sample_rate, _hop_size)
    except Exception as exc:  # noqa: BLE001
        _model_loaded_error = f"model load failed: {exc}"
        logger.exception(_model_loaded_error)
        _model_loaded = False


# --------------------------------------------------------------------------- #
# App + lifespan
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load in a background thread so /health is reachable while the checkpoint
    # loads (model load takes ~1-2 min and ~12 GB VRAM).
    loader = threading.Thread(target=_build_model, name="soulx-model-loader", daemon=True)
    loader.start()
    logger.info("SoulX sidecar started; loading model in background...")
    yield
    # Nothing to tear down: the process owns the GPU context.


app = FastAPI(title="SoulX-Singer GPU Sidecar", lifespan=lifespan)


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": _model_loaded,
        "device": _device,
        "control": DEFAULT_CONTROL,
        "vram_used_mb": _vram_used_mb(),
    }


class SynthesizeRequest(BaseModel):
    prompt_id: str
    control: str = Field(default=DEFAULT_CONTROL)
    seed: int = 0
    cfg: float = 2.5
    segments: List[Dict[str, Any]]


@app.post("/v1/synthesize")
def synthesize(req: SynthesizeRequest) -> Response:
    # 400: bad params.
    if req.control not in ALLOWED_CONTROL:
        raise HTTPException(status_code=400, detail=f"control must be one of {ALLOWED_CONTROL}")
    if not req.segments:
        raise HTTPException(status_code=400, detail="segments must be non-empty")

    # 404: unknown prompt_id (validated before touching the model/lock).
    _resolve_prompt_dir(req.prompt_id)

    # 503: model not ready.
    if not _model_loaded:
        raise HTTPException(
            status_code=503,
            detail=_model_loaded_error or "model not loaded",
            headers={"Retry-After": "5"},
        )

    # 503: busy (single-flight — one inference at a time).
    if not _infer_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=503,
            detail="inference in progress",
            headers={"Retry-After": "1"},
        )

    try:
        return _run_inference(req)
    finally:
        _infer_lock.release()


def _run_inference(req: SynthesizeRequest) -> Response:
    import torch  # noqa: WPS433

    _set_seed(req.seed)
    prompt_data = _load_prompt(req.prompt_id)
    use_fp16 = SOULX_FP16 and _device.startswith("cuda")

    # Total output length is taken from the last segment's time[1] (ms), exactly
    # like upstream process().
    last_segment = req.segments[-1]
    time_pair = last_segment.get("time", [0, 0])
    generated_len = int(time_pair[1] / 1000.0 * _sample_rate)
    if generated_len <= 0:
        raise HTTPException(status_code=500, detail="invalid segment time (non-positive length)")
    merged = np.zeros(generated_len, dtype=np.float32)

    for idx, target_meta in enumerate(req.segments):
        time_pair = target_meta.get("time", [0, 0])
        start_sample = int(time_pair[0] / 1000.0 * _sample_rate)
        end_sample = int(time_pair[1] / 1000.0 * _sample_rate)

        infer_target_data = _processor.process(target_meta, None)
        infer_data = {"prompt": prompt_data, "target": infer_target_data}

        try:
            with torch.no_grad():
                generated_audio = _model.infer(
                    infer_data,
                    auto_shift=False,
                    pitch_shift=0,
                    n_steps=SOULX_N_STEPS,
                    cfg=req.cfg,
                    control=req.control,
                    use_fp16=use_fp16,
                )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Inference failed on segment %d", idx)
            raise HTTPException(status_code=500, detail=f"inference failed: {exc}") from exc

        generated_audio = generated_audio.squeeze().cpu().numpy()
        gen_len = min(generated_audio.shape[0], merged.shape[0] - start_sample)
        if gen_len <= 0:
            continue
        merged[start_sample : start_sample + gen_len] = generated_audio[:gen_len]

    buf = io.BytesIO()
    sf.write(buf, merged, _sample_rate, format="WAV", subtype="PCM_16")
    logger.info(
        "Synthesized prompt_id=%s control=%s cfg=%s seed=%s segments=%d",
        req.prompt_id,
        req.control,
        req.cfg,
        req.seed,
        len(req.segments),
    )
    return Response(
        content=buf.getvalue(),
        media_type="audio/wav",
        headers={"X-Sample-Rate": str(_sample_rate)},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8010)
