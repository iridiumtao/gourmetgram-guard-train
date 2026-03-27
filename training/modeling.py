"""Shared model factory helpers for binary guard classifiers."""

from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


def build_binary_mobilenet(weights: str = "IMAGENET1K_V1") -> nn.Module:
    """Build a MobileNetV2 binary classifier with a single logit output."""
    resolved_weights = getattr(MobileNet_V2_Weights, weights)
    try:
        model = mobilenet_v2(weights=resolved_weights)
    except Exception:
        model = mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(in_features, 1),
    )
    return model


def freeze_batchnorm_for_head_training(model: nn.Module) -> nn.Module:
    """Keep BatchNorm layers in eval mode while the classifier head trains."""
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad = False
    return model


def freeze_batchnorm_eval(model: nn.Module) -> nn.Module:
    """Compatibility alias used by downstream training entrypoints."""
    return freeze_batchnorm_for_head_training(model)
