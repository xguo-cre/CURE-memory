import os
import torch
from PIL import Image
from transformers import LlamaTokenizer
from engine.llava.model import LlavaMistralForCausalLM
from engine.llava.conversation import conv_templates
from engine.llava.mm_utils import tokenizer_image_token, process_images
from engine.llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr

import logging
logging.getLogger('transformers').setLevel(logging.ERROR)


class CallArgs(BaseModel):
    question: str = Field(..., description='The question to ask')
    image_path: str | None = Field(None, description='Path to the medical image file (optional)')
    # call_reason: str = Field(..., description='The reason for calling this tool')


class LlavaMedTool(BaseTool):
    """
    Tool that performs medical visual question answering using LLaVA-Med.
    """
    name: str = 'llava_med_vqa'
    description: str = (
        'A tool that answers questions about biomedical images and general medical questions using LLaVA-Med. '
        'While it can process chest X-rays, it may not be as reliable for detailed chest X-ray analysis. '
        'Input should be a question and optionally a path to a medical image file.'
    )
    args_schema: type[BaseModel] = CallArgs

    _device: torch.device = PrivateAttr()
    _model: LlavaMistralForCausalLM = PrivateAttr()
    _tokenizer: LlamaTokenizer = PrivateAttr()

    def __init__(self, cache_dir: str, device: str | None = None):
        super().__init__()
        if not device:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self._device = torch.device(device)

        model_name = 'microsoft/llava-med-v1.5-mistral-7b'
        vision_tower_name = 'openai/clip-vit-large-patch14-336'
        model_path = os.path.join(cache_dir, model_name)
        vision_tower_path = os.path.join(cache_dir, vision_tower_name)
        self._tokenizer, self._model = self._load_pretrained_model(model_path, vision_tower_path)
        self._model.eval()
        # TODO self._model.forward 函数的参数需要添加 **kwargs 以配合新版本的 transformers，避免报错：
        #  LlavaMistralForCausalLM.forward() got an unexpected keyword argument 'cache_position'

    def _load_pretrained_model(self, model_path: str, vision_tower_path: str, dtype: torch.dtype = torch.float16):
        """Load LLaVA_Med model with modern transformers API."""
        tokenizer = LlamaTokenizer.from_pretrained(model_path)
        tokenizer.pad_token = tokenizer.eos_token
        model: LlavaMistralForCausalLM = LlavaMistralForCausalLM.from_pretrained(
            model_path, mm_vision_tower=vision_tower_path, dtype=dtype)
        model.get_vision_tower().load_model()
        model.to(device=self._device, dtype=dtype)
        return tokenizer, model

    def _process_input(self, question: str, image_path: str | None = None) \
            -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Processes model images and text inputs. Fixed some bugs in the MedRAX version."""
        question = DEFAULT_IMAGE_TOKEN + '\n' + question
        conv = conv_templates['vicuna_v1'].copy()
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(prompt, self._tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
        input_ids = input_ids.unsqueeze(0).to(self._device)
        attention_mask = input_ids.ne(self._tokenizer.pad_token_id).to(self._device)

        if image_path:
            image = Image.open(image_path)
            processor = self._model.get_vision_tower().image_processor
            image_tensor = process_images([image], processor, self._model.config)
            image_tensor = image_tensor.to(self._model.dtype).to(self._device)
            return input_ids, image_tensor, attention_mask
        else:
            return input_ids, None, attention_mask

    def _run(self, question: str, image_path: str, **kwargs) -> tuple[dict, dict]:
        """Answer a medical question, optionally based on an input image."""
        try:
            input_ids, image_tensor, attention_mask = self._process_input(question, image_path)
            with torch.inference_mode():
                output_ids = self._model.generate(inputs=input_ids, images=image_tensor,
                                                  attention_mask=attention_mask,
                                                  pad_token_id=self._tokenizer.pad_token_id,
                                                  do_sample=False,  use_cache=True, max_new_tokens=500)
            decoded = self._tokenizer.decode(output_ids[0], skip_special_tokens=True)
            decoded = decoded.replace('▁', ' ').strip()
            output = {'answer': decoded}
            return output, {'status': 'success'}
        except Exception as e:
            return {'error': str(e)}, {'status': 'error'}
