import os

import numpy as np
from transformers import pipeline
import torch
import timm
import onnxruntime
from huggingface_hub import snapshot_download
import folder_paths

from .shori import download_model, torch2pil

_hub_cache = os.path.join(folder_paths.models_dir, 'nsfw_detectors', 'hub')

def _ensure_model_local(repo_id):
    try:
        snapshot_download(repo_id, cache_dir=_hub_cache, local_files_only=True)
    except Exception:
        snapshot_download(repo_id, cache_dir=_hub_cache)

class NsfwDetector:
    '''NSFW检测模型基类'''
    def cal_nsfw_score(self, image):
        '''计算NSFW分数'''
        image = image.movedim(-1, 1)
        score = []
        for img_i in image:
            lis_res = self.model(torch2pil(img_i))
            for res in lis_res:
                if res['label'] == 'nsfw':
                    score.append(res['score'])
                    break
        return score

class FalconsaiDetector(NsfwDetector):
    '''Falconsai NSFW检测模型'''
    def __init__(self):
        model_id = 'Falconsai/nsfw_image_detection'
        _ensure_model_local(model_id)
        self.model = pipeline('image-classification', model=model_id,
                              model_kwargs={'cache_dir': _hub_cache, 'local_files_only': True})

class AdamcoddDetector(NsfwDetector):
    '''AdamCodd NSFW检测模型'''
    def __init__(self):
        model_id = 'AdamCodd/vit-base-nsfw-detector'
        _ensure_model_local(model_id)
        self.model = pipeline('image-classification', model=model_id,
                              model_kwargs={'cache_dir': _hub_cache, 'local_files_only': True})

class UmairrkhnDetector(NsfwDetector):
    '''Umairrkhn NSFW检测模型'''
    def __init__(self):
        model_id = 'umairrkhn/fine-tuned-nsfw-classification'
        _ensure_model_local(model_id)
        self.model = pipeline('image-classification', model=model_id,
                              model_kwargs={'cache_dir': _hub_cache, 'local_files_only': True})
    
class MarqoDetector:
    '''Marqo NSFW检测模型'''
    def __init__(self):
        model_id = 'Marqo/nsfw-image-detection-384'
        _ensure_model_local(model_id)
        _prev_offline = os.environ.get('HF_HUB_OFFLINE')
        os.environ['HF_HUB_OFFLINE'] = '1'
        try:
            self.model = timm.create_model(f'hf_hub:{model_id}', pretrained=True).eval()
        finally:
            if _prev_offline is None:
                os.environ.pop('HF_HUB_OFFLINE', None)
            else:
                os.environ['HF_HUB_OFFLINE'] = _prev_offline
        data_config = timm.data.resolve_model_data_config(self.model)
        self.transform = timm.data.create_transform(**data_config, is_training=False)
    
    def cal_nsfw_score(self, image):
        '''计算NSFW分数'''
        image = image.movedim(-1, 1)
        score = []
        for img_i in image:
            with torch.no_grad():
                img_i = self.transform(torch2pil(img_i)).unsqueeze(0)
                output = self.model(img_i).softmax(dim=-1).cpu()
                score.append(float(output[0,0]))
        return score

model_url = 'https://github.com/iola1999/nsfw-detect-onnx/releases/download/v1.0.0/model.onnx'
model_dir = os.path.join(folder_paths.models_dir, 'nsfw_detectors', 'gantman')
model_file = os.path.join(model_dir, 'model.onnx')

class GantmanDetector:
    '''GantMan NSFW检测模型'''
    def __init__(self):
        
        if not os.path.exists(model_file):
            if not os.path.exists(model_dir):
                os.makedirs(model_dir)
            download_model(model_url, model_file, 'GantMan')
        
        self.session = onnxruntime.InferenceSession(model_file)
        self.input_name = self.session.get_inputs()[0].name
    
    def cal_nsfw_score(self, image):
        '''计算NSFW分数'''
        image = image.movedim(-1, 1)
        score = []
        for img_i in image:
            img_i = torch2pil(img_i).resize((299, 299)).convert('RGB')
            img_i = np.array(img_i).astype(np.float32) / 255.0
            img_i = (img_i - 0.5) / 0.5  #  [-1, 1]
            img_i = np.expand_dims(img_i, axis=0)  # NHWC (1, 299, 299, 3)
            output = self.session.run(None, {self.input_name: img_i})[0]
            score.append(float(output[0,[1, 3, 4]].sum()))
        return score