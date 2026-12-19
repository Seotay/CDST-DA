"""Perceptual losses for the VGG19 AdaIN model.

Content: relu4_1 only, compared against the AdaIN feature t.
Style: mean and standard deviation at relu1_1/2_1/3_1/4_1.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class PA(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, source_feats, target_feats,
                source_labels, target_labels):

        source_feats = source_feats.float()
        target_feats = target_feats.float()

        source_protos = []
        target_protos = []

        # Source와 Target 모두 존재하는 class만 사용
        for label in torch.unique(source_labels):

            source_mask = source_labels == label
            target_mask = target_labels == label

            if not target_mask.any():
                continue

            source_proto = source_feats[source_mask].mean(dim=0)
            target_proto = target_feats[target_mask].mean(dim=0)

            source_protos.append(source_proto)
            target_protos.append(target_proto)

        # 공통 class가 없는 경우
        if len(source_protos) == 0:
            if self.reduction == "none":
                return source_feats.new_zeros((0,))
            return source_feats.sum() * 0.0 + target_feats.sum() * 0.0

        source_protos = torch.stack(source_protos, dim=0)  # [C, D]
        target_protos = torch.stack(target_protos, dim=0)  # [C, D]

        # Source Prototype 고정 → Target을 Source에 정렬
        losses = 1.0 - F.cosine_similarity(source_protos.detach(), target_protos, dim=1)

        if self.reduction == "mean":
            return losses.mean()

        elif self.reduction == "sum":
            return losses.sum()

        elif self.reduction == "none":
            return losses

        else:
            raise ValueError(f"Invalid reduction: {self.reduction}")


class AdaINLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def get_mean_std(self, feat):
        feat = feat.float()
        mean = feat.mean(dim=(2, 3), keepdim=True)
        var = feat.var(dim=(2, 3), keepdim=True, unbiased=False)
        return mean, torch.sqrt(var + self.eps)

    @staticmethod
    def content_loss(content_feature, content_target):
        if content_feature.shape != content_target.shape:
            raise ValueError("relu4_1 reconstructed feature and AdaIN target shapes differ.")
        return F.mse_loss(content_feature.float(), content_target.detach().float())

    def style_loss(self, generated_feats, target_feats=None, target_statistics=None):
        if (target_feats is None) == (target_statistics is None):
            raise ValueError("Provide either target_feats or target_statistics.")

        targets = target_feats if target_feats is not None else target_statistics
        if len(generated_feats) != 4 or len(targets) != 4:
            raise ValueError(
                "Expected relu1_1, relu2_1, relu3_1, relu4_1 features in that order."
            )

        style = generated_feats[0].float().new_zeros(())
        for index, generated_feat in enumerate(generated_feats):
            if generated_feat is None:
                raise ValueError(f"Missing generated style feature at index {index}.")

            if target_statistics is not None:
                target_mean, target_std = target_statistics[index]
            else:
                target_mean, target_std = self.get_mean_std(target_feats[index])

            generated_mean, generated_std = self.get_mean_std(generated_feat)
            if generated_mean.shape != target_mean.shape:
                raise ValueError(
                    f"Unpaired target style statistics at feature index {index}."
                )

            style = style + F.mse_loss(generated_mean, target_mean.detach().float())
            style = style + F.mse_loss(generated_std, target_std.detach().float())

        # Like the user's ResNet version, average the four equal-weight layers.
        # This merely rescales L_style relative to the paper's unnormalized sum;
        # main.py retains control of the overall Content/Style weights.
        return style

    def forward(self, generated_feats, target_feats=None, *, content_target,
                content_feature, target_statistics=None):
        content = self.content_loss(content_feature, content_target)
        style = self.style_loss(
            generated_feats, target_feats=target_feats,
            target_statistics=target_statistics,
        )
        return content, style
