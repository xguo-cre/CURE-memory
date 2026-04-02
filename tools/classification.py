from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr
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

PATHOLOGIES = ', '.join(xrv.datasets.default_pathologies) if xrv is not None else 'pathologies unavailable'


class CallArgs(BaseModel):
    image_path: str = Field(..., description='Path to the chest X-ray image file')
    # call_reason: str = Field(..., description='The reason for calling this tool')


class ChestXRayClassificationTool(BaseTool):
    """
    Tool that classifies chest X-ray images for multiple pathologies.
    This tool uses a pre-trained DenseNet model to analyze chest X-ray images and
    predict the likelihood of various pathologies.
    """
    name: str = 'chest_xray_classification'
    description: str = (
        'A tool that analyzes chest X-ray images and classifies them for 18 different pathologies. '
        'Output a dictionary of pathologies and their predicted probabilities (0 to 1). '
        'Pathologies include: ') + PATHOLOGIES + '. ' + (
            'This tool has deterministic output for the same image and arguments, '
            'so there is no need to call it repeatedly if cached results are already available.'
        )
    args_schema: type[BaseModel] = CallArgs

    _device: Any = PrivateAttr()
    _model: Any = PrivateAttr(default=None)
    _transform: Any = PrivateAttr(default=None)
    _available: bool = PrivateAttr(default=False)
    _init_error: str | None = PrivateAttr(default=None)

    def __init__(self, cache_dir: str, device: str | None = None):
        super().__init__()
        if _IMPORT_ERROR is not None:
            self._init_error = f'classification dependencies unavailable: {_IMPORT_ERROR}'
            return
        if not device:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self._device = torch.device(device)

        try:
            model_name: str = 'densenet121-res224-all'
            self._model = xrv.models.DenseNet(weights=model_name, cache_dir=cache_dir)
            self._model.to(self._device).eval()

            self._transform = torchvision.transforms.Compose([
                xrv.datasets.XRayCenterCrop(),
                xrv.datasets.XRayResizer(224)
            ])
            self._available = True
        except Exception as exc:
            self._init_error = str(exc)

    def _process_image(self, image_path: str) -> torch.Tensor:
        """
        Process the input chest X-ray image for model inference.
        This method loads the image, normalizes it, applies necessary transformations,
        and prepares it as a torch.Tensor for model input.
        """
        img = skimage.io.imread(image_path)
        # 处理非灰度输入
        if len(img.shape) > 2:
            img = img[:, :, 0]

        img = xrv.datasets.normalize(img, 255)
        img = self._transform(img[None, :, :])
        img = torch.from_numpy(img).to(self._device)
        return img

    def _run(self, image_path: str, **kwargs) -> tuple[dict, dict]:
        """
        Classify the chest X-ray image for multiple pathologies.
        Return a tuple containing the classification results (pathologies and their probabilities from 0 to 1)
        and any additional metadata.
        """
        if not self._available or self._model is None or self._transform is None:
            return {'error': self._init_error or 'classification tool is unavailable', 'degraded': True}, {'status': 'error'}
        try:
            img = self._process_image(image_path)
            with torch.inference_mode():
                output = self._model(img).cpu()[0]
            output = dict(zip(xrv.datasets.default_pathologies, output.numpy()))
            output['metadata'] = {
                'note': 'Probabilities range from 0 to 1, with higher values indicating '
                        'higher likelihood of the condition. For interpretive guidance: '
                        'probabilities > 0.7 indicate likely presence; '
                        'probabilities < 0.3 indicate likely absence; '
                        'probabilities between 0.3 and 0.7 indicate uncertainty and '
                        'should not be treated as reliable evidence for presence or absence. '
                        'These thresholds are heuristic and not definitive diagnostic criteria.'
            }
            return output, {'status': 'success'}
        except Exception as e:
            return {'error': str(e)}, {'status': 'error'}
