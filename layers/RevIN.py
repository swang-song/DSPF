import torch
import torch.nn as nn


class RevIN(nn.Module):
    def __init__(self, num_features: int, eps=1e-5, affine=True, use_RevINStd=True, use_eps_in_denorm=True):
        """
        :param num_features: the number of features or channels
        :param eps: a value added for numerical stability
        :param affine: if True, RevIN has learnable affine parameters
        :param use_eps_in_denorm: if True, use eps in denormalization; if False, use original std without eps
        """
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.use_RevINStd = use_RevINStd
        self.use_eps_in_denorm = use_eps_in_denorm
        if self.affine:
            self._init_params()

    def forward(self, x, mode:str):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else: raise NotImplementedError
        return x

    def _init_params(self):
        # initialize RevIN params: (C,)
        if self.use_RevINStd:
            self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim-1))
        self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        if self.use_RevINStd:
            # Store both with and without eps for denormalization
            self.stdev_with_eps = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()
            self.stdev_without_eps = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False)).detach()
            # For normalization, always use stdev with eps to avoid division by zero
            self.stdev = self.stdev_with_eps

    def _normalize(self, x):
        x = x - self.mean
        if self.use_RevINStd:
            x = x / self.stdev
        if self.affine:
            if self.use_RevINStd:
                x = x * self.affine_weight
            x = x + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = x - self.affine_bias
            if self.use_RevINStd:
                x = x / (self.affine_weight + self.eps*self.eps)
        if self.use_RevINStd:
            # Use the appropriate stdev based on the flag
            stdev_to_use = self.stdev_with_eps if self.use_eps_in_denorm else self.stdev_without_eps
            x = x * stdev_to_use
        x = x + self.mean
        return x
