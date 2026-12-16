import torch
from . import audio


def native_runner(model, device):
    model = model.to(device).eval()

    @torch.no_grad()
    def run(low, rate, up, scale):
        native = torch.as_tensor(low, dtype=torch.float32, device=device)[None, None]
        base = torch.as_tensor(up, dtype=torch.float32, device=device)[None, None]
        return model({scale: native}, "audio1", base)[0, 0].cpu().numpy()

    return run


def preupsampling_runner(model, device):
    model = model.to(device).eval()

    @torch.no_grad()
    def run(low, rate, up, scale):
        base = torch.as_tensor(up, dtype=torch.float32, device=device)[None, None]
        conditioning = torch.tensor([scale], device=device)
        features = model(audio.wav_to_feat(base), "audio1", conditioning).float()
        return audio.feat_to_wav(features, base.shape[-1])[0, 0].cpu().numpy()

    return run
