import torch
import torch.nn as nn


class MixStyle(nn.Module):

    def __init__(self, mixing_weight=1.0, eps=1e-5):
        super().__init__()
        self.mixing_weight = mixing_weight
        self.eps = eps

    def get_stat(self, feat):
        mean = feat.mean(dim=(2, 3), keepdim=True)
        var = feat.var(dim=(2, 3), keepdim=True, unbiased=True)
        std = torch.sqrt(var + self.eps)

        return mean, std

    def apply_style(self, s_feat, t_feat, target_indices=None):
        assert s_feat.shape[:2] == t_feat.shape[:2]

        s_mean, s_std = self.get_stat(s_feat)
        t_mean, t_std = self.get_stat(t_feat)

        if target_indices is not None:
            t_mean = t_mean[target_indices]
            t_std = t_std[target_indices]

        assert s_feat.size(0) == t_mean.size(0)

        mixed_mean = ((1 - self.mixing_weight) * s_mean + self.mixing_weight * t_mean)
        mixed_std = ((1 - self.mixing_weight) * s_std + self.mixing_weight * t_std)
        normalized_source = (s_feat - s_mean) / s_std
        st_feat = (mixed_std * normalized_source+ mixed_mean)

        return st_feat

    def forward(self, s_feat, t_feat, target_indices=None):
        return self.apply_style(s_feat, t_feat, target_indices)