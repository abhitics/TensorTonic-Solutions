import torch

def neuron_backward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:
    """
    Returns a tuple of tensors: output, input gradients, weight gradients, bias gradient.
    """
    upstream=upstream_gradient
    o=torch.tanh(torch.sum(inputs*weights)+bias)
    local_grad=upstream*(1-o.square())
    input_grad=local_grad*weights
    w_grad=local_grad*inputs
    b_grad=local_grad
    return (o,input_grad,w_grad,b_grad)
