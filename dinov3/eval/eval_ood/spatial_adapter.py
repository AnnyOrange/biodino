"""Common information budget for frozen OOD box detection encoders."""
import torch
import torch.nn.functional as F


class CommonFieldBackbone(torch.nn.Module):
    """Use the entire same padded detector field at224 for every encoder.

    Return features on the detector's original stride16 grid so boxes and the
    shared head keep the same coordinate system. Architecture-required resizing
    inside an FM cannot introduce extra source-image information.
    """
    def __init__(self, inner):
        super().__init__()
        self.inner=inner
        for parameter in self.parameters():parameter.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def get_intermediate_layers(self, images, n=1, reshape=True, **kwargs):
        if not reshape:raise ValueError('OOD detector requires spatial maps')
        grid=(images.shape[-2]//16,images.shape[-1]//16)
        pixels=F.interpolate(images,size=(224,224),mode='bilinear',align_corners=False,antialias=True)
        maps=self.inner.get_intermediate_layers(pixels,n=n,reshape=True,**kwargs)
        return [F.interpolate(x.float(),size=grid,mode='bilinear',align_corners=False) for x in maps]
