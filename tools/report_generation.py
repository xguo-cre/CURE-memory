import os
from PIL import Image
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr
from typing import Any

try:
    import torch
    from transformers import BertTokenizer, ViTImageProcessor, VisionEncoderDecoderModel, GenerationConfig
    _IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - exercised via availability checks
    torch = None  # type: ignore[assignment]
    BertTokenizer = None  # type: ignore[assignment]
    ViTImageProcessor = None  # type: ignore[assignment]
    VisionEncoderDecoderModel = None  # type: ignore[assignment]
    GenerationConfig = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc


class CallArgs(BaseModel):
    image_path: str = Field(..., description='Path to the chest X-ray image file')
    # call_reason: str = Field(..., description='The reason for calling this tool')


class ChestXRayReportGenerationTool(BaseTool):
    """
    Tool that generates comprehensive chest X-ray reports with both findings and impressions.

    This tool uses two Vision-Encoder-Decoder models (ViT-BERT) trained on CheXpert
    and MIMIC-CXR datasets to generate structured radiology reports. It automatically
    generates both detailed findings and impression summaries for each chest X-ray,
    following standard radiological reporting format.

    The tool uses:
    - Findings model: Generates detailed observations of all visible structures
    - Impression model: Provides concise clinical interpretation and key diagnoses
    """

    name: str = 'chest_xray_report_generation'
    description: str = (
        'A tool that analyzes chest X-ray images and generates comprehensive radiology reports containing '
        'both detailed findings and impression summaries. Input should be the path to a chest X-ray image file. '
        'Output is a structured report with both detailed observations and key clinical conclusions. '
        'This tool has deterministic output for the same image and arguments, '
        'so there is no need to call it repeatedly if cached results are already available.'
    )
    args_schema: type[BaseModel] = CallArgs

    _device: Any = PrivateAttr()
    _findings_model: Any = PrivateAttr(default=None)
    _findings_tokenizer: Any = PrivateAttr(default=None)
    _findings_processor: Any = PrivateAttr(default=None)
    _impression_model: Any = PrivateAttr(default=None)
    _impression_tokenizer: Any = PrivateAttr(default=None)
    _impression_processor: Any = PrivateAttr(default=None)
    _generation_args: dict[str, object] = PrivateAttr()
    _available: bool = PrivateAttr(default=False)
    _init_error: str | None = PrivateAttr(default=None)

    def __init__(self, cache_dir: str, device: str | None = None):
        super().__init__()
        self._generation_args = {
            'num_return_sequences': 1,
            'max_length': 128,
            'use_cache': True,
            'num_beams': 2,
        }
        if _IMPORT_ERROR is not None:
            self._init_error = f'report generation dependencies unavailable: {_IMPORT_ERROR}'
            return
        if not device:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self._device = torch.device(device)

        try:
            # Initialize findings model
            findings_name = os.path.join(cache_dir, 'IAMJB/chexpert-mimic-cxr-findings-baseline')  # noqa
            self._findings_model = VisionEncoderDecoderModel.from_pretrained(findings_name)
            self._findings_model.to(self._device).eval()
            self._findings_tokenizer = BertTokenizer.from_pretrained(findings_name)
            self._findings_processor = ViTImageProcessor.from_pretrained(findings_name)

            # Initialize impression model
            impression_name = os.path.join(cache_dir, 'IAMJB/chexpert-mimic-cxr-impression-baseline')  # noqa
            self._impression_model = VisionEncoderDecoderModel.from_pretrained(impression_name)
            self._impression_model.to(self._device).eval()
            self._impression_tokenizer = BertTokenizer.from_pretrained(impression_name)
            self._impression_processor = ViTImageProcessor.from_pretrained(impression_name)
            self._available = True
        except Exception as exc:
            self._init_error = str(exc)

    def _process_image(self, image_path: str, processor: ViTImageProcessor,
                       model: VisionEncoderDecoderModel) -> torch.Tensor:
        """Process the input image for a specific model."""
        image = Image.open(image_path).convert('RGB')
        pixel_values = processor(image, return_tensors="pt").pixel_values
        # 调整图像到模型指定输入尺寸
        expected_size = model.config.encoder.image_size
        actual_size = pixel_values.shape[-1]
        if expected_size != actual_size:
            pixel_values = torch.nn.functional.interpolate(
                pixel_values,
                size=(expected_size, expected_size),
                mode='bilinear',
                align_corners=False,
            )
        pixel_values = pixel_values.to(self._device)
        return pixel_values

    def _generate(self, pixel_values: torch.Tensor, model: VisionEncoderDecoderModel, tokenizer: BertTokenizer) -> str:
        """Generate a report section using the specified model."""
        model_specific_config = {
            'bos_token_id': model.config.decoder.bos_token_id,
            'eos_token_id': model.config.decoder.eos_token_id,
            'pad_token_id': model.config.decoder.pad_token_id,
            'decoder_start_token_id': tokenizer.cls_token_id,
        }
        generation_config = GenerationConfig(**self._generation_args, **model_specific_config)
        generated_ids = model.generate(pixel_values, generation_config=generation_config)
        return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    def _run(self, image_path: str, **kwargs) -> tuple[dict, dict]:
        """Generate a comprehensive chest X-ray report containing both findings and impression."""
        if not self._available:
            return {'error': self._init_error or 'report generation tool is unavailable', 'degraded': True}, {'status': 'error'}
        try:
            # Process image for both models
            findings_pixels = self._process_image(image_path, self._findings_processor, self._findings_model)
            impression_pixels = self._process_image(image_path, self._impression_processor, self._impression_model)

            # Generate both sections
            with torch.inference_mode():
                findings_text = self._generate(findings_pixels, self._findings_model, self._findings_tokenizer)
                impression_text = self._generate(impression_pixels, self._impression_model, self._impression_tokenizer)

            # Combine into formatted report
            output = {
                'findings': findings_text,
                'impression': impression_text
            }
            return output, {'status': 'success'}
        except Exception as e:
            return {'error': str(e)}, {'status': 'error'}
