from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch  # Preload CUDA DLLs shipped with the PyTorch wheel.
import onnxruntime as ort


def _register_torch_cuda_dlls() -> None:
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if not torch_lib.exists():
        return
    os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(torch_lib))
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass


_register_torch_cuda_dlls()


class OrtDetector:
    def __init__(self, onnx_path: str | Path, imgsz: int = 640, providers: list[str] | None = None) -> None:
        self.imgsz = imgsz
        available = ort.get_available_providers()
        if providers is None:
            providers = [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"] if p in available]
        self.requested_providers = list(providers)
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.providers = self.session.get_providers()
        if "CUDAExecutionProvider" in self.requested_providers and (
            not self.providers or self.providers[0] != "CUDAExecutionProvider"
        ):
            raise RuntimeError(
                f"requested CUDA EP but session is using {self.providers}. "
                "Keep onnxruntime-gpu 1.20.2 and ensure PyTorch CUDA DLLs are visible."
            )

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        img = cv2.resize(frame, (self.imgsz, self.imgsz))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))[None]
        return np.ascontiguousarray(img)

    def preprocess_batch(self, frames: list[np.ndarray]) -> np.ndarray:
        blobs = [self.preprocess(frame)[0] for frame in frames]
        return np.ascontiguousarray(np.stack(blobs, axis=0))

    def infer(self, frame: np.ndarray) -> np.ndarray:
        blob = self.preprocess(frame)
        outputs = self.session.run(None, {self.input_name: blob})
        return outputs[0]

    def infer_batch(self, frames: list[np.ndarray]) -> np.ndarray:
        blob = self.preprocess_batch(frames)
        outputs = self.session.run(None, {self.input_name: blob})
        return outputs[0]

    def infer_iobinding(self, frame: np.ndarray) -> np.ndarray:
        blob = self.preprocess(frame)
        return self.infer_blob_iobinding(blob)

    def infer_batch_iobinding(self, frames: list[np.ndarray]) -> np.ndarray:
        blob = self.preprocess_batch(frames)
        return self.infer_blob_iobinding(blob)

    def infer_blob_iobinding(self, blob: np.ndarray) -> np.ndarray:
        io_binding = self.session.io_binding()
        device = "cuda" if self.providers and self.providers[0] == "CUDAExecutionProvider" else "cpu"
        ort_input = ort.OrtValue.ortvalue_from_numpy(blob, device, 0)
        io_binding.bind_ortvalue_input(self.input_name, ort_input)
        io_binding.bind_output(self.output_name, device)
        self.session.run_with_iobinding(io_binding)
        outputs = io_binding.copy_outputs_to_cpu()
        return outputs[0]
