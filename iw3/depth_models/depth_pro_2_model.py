from dataclasses import replace
from importlib import import_module
from importlib.util import find_spec
from os import path
from threading import Event
from typing import Any

import torch
from PIL import Image
from torch import nn

from ..base_depth_model import HUB_MODEL_DIR, BaseDepthModel
from ..dilation import dilate_edge, edge_dilation_is_enabled
from .depth_anything_model import batch_preprocess

MODEL_PRESETS = {
    "DepthPro2_S": "depthpro2-s",
    "DepthPro2_Stream_S": "depthpro2-s",
    "DepthPro2_B": "depthpro2-b",
    "DepthPro2_Stream_B": "depthpro2-b",
    "DepthPro2_L": "depthpro2-l",
    "DepthPro2_Stream_L": "depthpro2-l",
    "DepthPro2_H": "depthpro2-h",
    "DepthPro2_Stream_H": "depthpro2-h",
}
CHECKPOINTS = {
    "depthpro2-s": "depthpro2-s-bgcc6f8bg3.pt",
    "depthpro2-b": "depthpro2-b-xb7m9egktw.pt",
    "depthpro2-l": "depthpro2-l-tegstu7fim.pt",
    "depthpro2-h": "depthpro2-h-eivtm5w7m5.pt",
}
INSTALL_COMMAND = "python -m pip install -r requirements-depth-pro-2.txt"


class DepthPro2Model(BaseDepthModel):
    order = 21

    def __init__(self, model_type: str) -> None:
        super().__init__(model_type)
        self.resolution = 504
        self.amp_dtype = torch.float32
        self.streams: list[Any] = []
        self.stream_settings: tuple[torch.Size, torch.dtype, int, bool] | None = None

    @classmethod
    def get_name(cls) -> str:
        return "DepthPro2"

    @classmethod
    def supported(cls, model_type: str) -> bool:
        return model_type in MODEL_PRESETS

    @classmethod
    def get_model_types(cls) -> list[str]:
        return list(MODEL_PRESETS)

    @classmethod
    def get_model_path(cls, model_type: str) -> str:
        return path.join(HUB_MODEL_DIR, "checkpoints", CHECKPOINTS[MODEL_PRESETS[model_type]])

    @classmethod
    def get_model_url(cls, model_type: str) -> str:
        checkpoint = CHECKPOINTS[MODEL_PRESETS[model_type]]
        return f"https://ml-site.cdn-apple.com/models/depth-pro-2/{checkpoint}"

    @classmethod
    def has_checkpoint_file(cls, model_type: str) -> bool:
        return cls.supported(model_type) and path.isfile(cls.get_model_path(model_type))

    @classmethod
    def has_auto_download(cls, model_type: str) -> bool:
        return cls.supported(model_type)

    @classmethod
    def is_model_available(cls, model_type: str) -> bool:
        return cls.supported(model_type) and find_spec("depth_pro_2") is not None

    @classmethod
    def multi_gpu_supported(cls, model_type: str) -> bool:
        return False

    @classmethod
    def force_update(cls) -> None:
        # The optional runtime is pinned in requirements-depth-pro-2.txt.
        pass

    @classmethod
    def download(cls, model_type: str, stop_event: Event | None = None, tqdm_fn: Any = None) -> bool:
        if find_spec("depth_pro_2") is None:
            raise RuntimeError(f"Apple Depth Pro 2 requires its optional runtime. Run: {INSTALL_COMMAND}")
        return super().download(model_type, stop_event=stop_event, tqdm_fn=tqdm_fn)

    def is_metric(self) -> bool:
        return False

    def is_image_supported(self) -> bool:
        return not self.is_streaming()

    def is_streaming(self) -> bool:
        return self.model_type.startswith("DepthPro2_Stream_")

    def load_model(self, model_type: str, resolution: int | None, device: torch.device) -> nn.Module:
        depth_pro_2 = import_module("depth_pro_2")
        # Stereo synthesis consumes inverse depth, so no focal length estimator is needed.
        config = replace(
            depth_pro_2.PRESETS[MODEL_PRESETS[model_type]],
            checkpoint_uri=self.get_model_path(model_type),
            fov_checkpoint_uri=None,
        )
        self.resolution = max(32, resolution) if resolution else 504
        if device.type == "cuda":
            with torch.cuda.device(device):
                supports_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            self.amp_dtype = torch.bfloat16 if supports_bf16 else torch.float32
        else:
            self.amp_dtype = torch.float32
        self.reset_state()
        model, _ = depth_pro_2.create_model_and_transforms(config, device=device, precision=self.amp_dtype)
        return model

    def reset_state(self) -> None:
        self.streams.clear()
        self.stream_settings = None

    @torch.inference_mode()
    def infer(
        self,
        x: torch.Tensor | Image.Image,
        tta: bool = False,
        low_vram: bool = False,
        enable_amp: bool = True,
        edge_dilation: int | tuple[int, int] = 0,
        depth_aa: bool = False,
        alpha: torch.Tensor | list[torch.Tensor | None] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        x_batch, alpha, is_batch, batch_size = self._prepare_infer_input(x, alpha=alpha)
        frames = batch_preprocess(
            x_batch.to(device=self.device, dtype=torch.float32), self.resolution, limit_resolution=self.limit_resolution
        )
        precision = self.amp_dtype if enable_amp else torch.float32
        model: Any = self.get_model()
        model.precision = precision

        streaming = self.is_streaming()
        if streaming:
            window = 4 if low_vram else 16
            settings = (frames.shape[1:], precision, window, tta)
            if self.stream_settings != settings:
                self.reset_state()
                self.streams = [model.stream(window=window, mode="unbuffered") for _ in range(2 if tta else 1)]
                self.stream_settings = settings

        predictions = []
        for frame in frames:
            if streaming:
                depth = self.streams[0].step(frame)[0]["inverse_depth"]
                if tta:
                    flipped_depth = self.streams[1].step(frame.flip((-1,)))[0]["inverse_depth"]
            else:
                depth = model.predict_inverse_depth(frame.unsqueeze(0))[0]
                if tta:
                    flipped_depth = model.predict_inverse_depth(frame.flip((-1,)).unsqueeze(0))[0]
            if tta:
                depth = (depth + flipped_depth.flip((-1,))) * 0.5
            predictions.append(depth)

        depth_batch = torch.stack(predictions).unsqueeze(1).float()
        depth_batch = self.apply_alpha_mask(depth_batch, alpha)
        if edge_dilation_is_enabled(edge_dilation):
            depth_batch = dilate_edge(depth_batch, edge_dilation)
        return self._restore_infer_output(depth_batch, is_batch=is_batch, orig_batch_size=batch_size)
