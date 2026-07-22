import torch
import torch.nn as nn
import numpy as np

class UnifiedGuidedBackprop:
    def __init__(self, model: nn.Module):
        self.model = model
        self.image_reconstruction = None
        self.activation_maps = []
        self.model.eval()
        self._register_hooks()

    def _register_hooks(self):
        def first_layer_hook(module, grad_in, grad_out):
            self.image_reconstruction = grad_in[0]

        def forward_hook(module, input, output):
            self.activation_maps.append(output)

        def backward_hook(module, grad_in, grad_out):
            grad = self.activation_maps.pop()
            grad[grad > 0] = 1.0
            positive_grad_out = torch.clamp(grad_out[0], min=0.0)
            return (positive_grad_out * grad,)

        for name, module in self.model.named_modules():
            if isinstance(module, nn.ReLU):
                module.register_forward_hook(forward_hook)
                module.register_full_backward_hook(backward_hook)

        first_layer = list(self.model.children())[0]
        if isinstance(first_layer, nn.Sequential):
            first_layer = first_layer[0]
        first_layer.register_full_backward_hook(first_layer_hook)

    def compute_gradients(self, input_tensor: torch.Tensor, target_class: int = 1) -> np.ndarray:
        self.model.zero_grad()
        output = self.model(input_tensor)
        
        grad_target = torch.zeros_like(output)
        if output.dim() == 3:  # 阶段一 序列/Bin 维度[cite: 4]
            grad_target[0, :, target_class] = 1.0
        else:  # 阶段二 分类维度[cite: 5]
            grad_target[0, target_class] = 1.0
            
        output.backward(grad_target)
        return self.image_reconstruction.detach().cpu().numpy()