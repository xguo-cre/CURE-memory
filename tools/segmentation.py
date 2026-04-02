import json
import numpy as np
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr, field_validator
from typing import Any

try:
    import skimage
    import torch
    import torchvision
    import torchxrayvision as xrv
    _IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - exercised via availability checks
    skimage = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    torchvision = None  # type: ignore[assignment]
    xrv = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc

AVAILABLE_ORGANS = ', '.join(xrv.baseline_models.chestx_det.PSPNet.targets) if xrv is not None else 'unavailable'


class CallArgs(BaseModel):
    image_path: str = Field(..., description='Path to the chest X-ray image file')
    organs: list[str] | None = Field(
        None, description='List of organs to segment. If None, all available organs will be segmented. '
                          'Available organs: ' + AVAILABLE_ORGANS)
    # call_reason: str = Field(..., description='The reason for calling this tool')

    @field_validator('organs', mode='before')
    @classmethod
    def parse_organs(cls, v):
        if isinstance(v, str):
            return json.loads(v)
        return v


class OrganMetrics(BaseModel):
    """Detailed metrics for a segmented organ."""
    # Basic metrics
    area_pixels: int = Field(..., description='Area in pixels')
    area_cm2: float = Field(..., description='Approximate area in cm²')
    centroid: tuple[float, float] = Field(..., description='(y, x) coordinates of centroid')
    bbox: tuple[int, int, int, int] = Field(..., description='Bounding box coordinates (min_y, min_x, max_y, max_x)')

    # Size metrics
    width: int = Field(..., description='Width of the organ in pixels')
    height: int = Field(..., description='Height of the organ in pixels')
    aspect_ratio: float = Field(..., description='Height/width ratio')

    # Position metrics
    relative_position: dict[str, float] = Field(..., description='Position relative to image boundaries (0-1 scale)')

    # Analysis metrics
    mean_intensity: float = Field(..., description='Mean pixel intensity in the organ region')
    std_intensity: float = Field(..., description='Standard deviation of pixel intensity')
    confidence_score: float = Field(..., description='Model confidence score for this organ')


class ChestXRaySegmentationTool(BaseTool):
    """Tool for performing detailed segmentation analysis of chest X-ray images."""
    name: str = 'chest_xray_segmentation'
    description: str = (
        'Segments chest X-ray images to specified anatomical structures. '
        'Available organs: Left/Right Clavicle (collar bones), Left/Right Scapula (shoulder blades), '
        'Left/Right Lung, Left/Right Hilus Pulmonis (lung roots), Heart, Aorta, '  # noqa
        'Facies Diaphragmatica (diaphragm), Mediastinum (central cavity), Weasand (esophagus), and Spine. '  # noqa
        'Returns segmentation visualization and comprehensive metrics. '
        'This tool has deterministic output for the same image and arguments, '
        'so there is no need to call it repeatedly if cached results are already available. '
    )
    args_schema: type[BaseModel] = CallArgs

    _device: Any = PrivateAttr()
    _model: Any = PrivateAttr(default=None)
    _transform: Any = PrivateAttr(default=None)
    _organ_map: dict[str, int] = PrivateAttr()
    _pixel_spacing_mm: float = PrivateAttr()
    _available: bool = PrivateAttr(default=False)
    _init_error: str | None = PrivateAttr(default=None)

    def __init__(self, cache_dir: str, device: str | None = None):
        super().__init__()
        if _IMPORT_ERROR is not None:
            self._init_error = f'segmentation dependencies unavailable: {_IMPORT_ERROR}'
            self._organ_map = {}
            self._pixel_spacing_mm = 0.2
            return
        if not device:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self._device = torch.device(device)

        try:
            self._model = xrv.baseline_models.chestx_det.PSPNet(cache_dir=cache_dir)
            self._model.to(self._device).eval()

            self._transform = torchvision.transforms.Compose([
                xrv.datasets.XRayCenterCrop(),
                xrv.datasets.XRayResizer(512)
            ])

            self._organ_map = {name: i for i, name in enumerate(xrv.baseline_models.chestx_det.PSPNet.targets)}
            self._available = True
        except Exception as exc:
            self._init_error = str(exc)
            self._organ_map = {}
        self._pixel_spacing_mm = 0.2

    def _map_organ(self, organs: list[str] | None) -> list[str]:
        """Validate and get organ indices"""
        if organs:
            organs = [o.strip() for o in organs]
            if invalid_organs := [o for o in organs if o not in self._organ_map]:
                raise ValueError(f'Invalid organs specified: {invalid_organs}')
        else:
            organs = list(self._organ_map.keys())
        return organs

    def _process_image(self, image_path: str) -> tuple[torch.Tensor, np.ndarray]:
        """
        Process the input chest X-ray image for model inference.
        This method loads the image, normalizes it, applies necessary transformations,
        and prepares it as a torch.Tensor for model input.
        """
        original_img = skimage.io.imread(image_path)
        # 处理非灰度输入
        if len(original_img.shape) > 2:
            original_img = original_img[:, :, 0]

        img = xrv.datasets.normalize(original_img, 255)
        img = self._transform(img[None, :, :])
        img = torch.from_numpy(img).to(self._device)
        return img, original_img

    @staticmethod
    def _align_mask_to_original(mask: np.ndarray, original_shape: tuple[int, int]) -> np.ndarray:
        """
        Align a mask from the transformed (cropped/resized) space back to the full original image.
        Assumes that the transform does a center crop and then resizes to (512,512).
        """
        orig_h, orig_w = original_shape
        crop_size = min(orig_h, orig_w)
        crop_top = (orig_h - crop_size) // 2
        crop_left = (orig_w - crop_size) // 2

        # Resize mask (from 512x512) to the cropped region size
        resized_mask = skimage.transform.resize(mask, (crop_size, crop_size),
                                                order=0, preserve_range=True, anti_aliasing=False)
        full_mask = np.zeros(original_shape)
        full_mask[crop_top : crop_top + crop_size, crop_left : crop_left + crop_size] = resized_mask
        return full_mask.astype(bool)

    def _compute_organ_metrics(self, mask: np.ndarray, original_img: np.ndarray,
                               confidence_score: float, precision: int = 2) -> OrganMetrics | None:
        """Compute comprehensive metrics for a single organ mask."""
        if not mask.sum():
            return None

        # Align mask to the original image coordinates if needed
        if mask.shape != original_img.shape:
            mask = self._align_mask_to_original(mask, original_img.shape)

        props = skimage.measure.regionprops(mask.astype(np.uint8))
        if not props:
            return None
        props = props[0]

        # 计算所有指标，都取 precision 位小数
        area_pixels = props.area
        area_cm2 = round(area_pixels * (self._pixel_spacing_mm / 10) ** 2, precision)
        centroid = tuple(round(i, precision) for i in props.centroid)
        bbox = props.bbox
        width = props.bbox[3] - props.bbox[1]
        height = props.bbox[2] - props.bbox[0]
        aspect_ratio = round(height / width, precision)
        img_height, img_width = mask.shape
        cy, cx = props.centroid
        relative_position = {
            'top': round(cy / img_height, precision),
            'left': round(cx / img_width, precision),
            'center_dist': round(np.sqrt(((cy / img_height - 0.5) ** 2 + (cx / img_width - 0.5) ** 2)), precision),
        }
        organ_pixels = original_img[mask]
        mean_intensity = round(organ_pixels.mean(), precision) if len(organ_pixels) > 0 else 0
        std_intensity = round(organ_pixels.std(), precision) if len(organ_pixels) > 0 else 0
        confidence_score = round(confidence_score, precision)

        return OrganMetrics(
            area_pixels=area_pixels,
            area_cm2=area_cm2,
            centroid=centroid,
            bbox=bbox,
            width=width,
            height=height,
            aspect_ratio=aspect_ratio,
            relative_position=relative_position,
            mean_intensity=mean_intensity,
            std_intensity=std_intensity,
            confidence_score=confidence_score,
        )

    def _compute_metrics(self, original_img: np.ndarray, organs: list[str],
                         pred_masks: torch.Tensor, pred_probs: torch.Tensor) -> dict:
        """Compute metrics for selected organs"""
        results = {}
        for organ in organs:
            mask = pred_masks[0, self._organ_map[organ]].cpu().numpy()
            # 加了 [mask] 从而让指标计算正确，否则越小的区域信心会越低
            prob = float(pred_probs[0, self._organ_map[organ]][mask].mean().cpu())
            results[organ] = self._compute_organ_metrics(mask, original_img, prob)
        return results

    def _run(self, image_path: str, organs: list[str] | None = None, **kwargs) -> tuple[dict, dict]:
        """Run segmentation analysis for specified organs."""
        if not self._available or self._model is None or self._transform is None:
            return {'error': self._init_error or 'segmentation tool is unavailable', 'degraded': True}, {'status': 'error'}
        try:
            organs = self._map_organ(organs)
            img, original_img = self._process_image(image_path)
            with torch.inference_mode():
                pred = self._model(img)
            pred_probs = torch.sigmoid(pred)  # 将预测的 logits 转换为 [0,1] 概率
            pred_masks = pred_probs > 0.5  # 概率 > 0.5 的是前景，否则是背景
            results = self._compute_metrics(original_img, organs, pred_masks, pred_probs)
            output = {organ: metrics.model_dump() for organ, metrics in results.items() if metrics is not None}
            output['metadata'] = {
                'img_size': original_img.shape,
                'pixel_spacing_mm': self._pixel_spacing_mm,
                'note': 'The area measurements (area_cm2) are approximate estimates derived using an assumed '
                        'pixel spacing of 0.2 mm, as the input image does not contain original DICOM spatial '
                        'calibration metadata. Therefore, these area values do not reflect true anatomical '
                        'dimensions and should be interpreted for relative and qualitative reference only.'
            }
            return output, {'status': 'success'}
        except Exception as e:
            return {'error': str(e)}, {'status': 'error'}
