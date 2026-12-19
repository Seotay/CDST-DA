import torch
import torch.nn as nn
from torchvision.models import vgg19
from model.mixstyle import MixStyle


decoder = nn.Sequential(
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 256, (3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2, mode='nearest'),

    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),

    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),

    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    
    nn.Conv2d(256, 128, (3, 3)),
    nn.ReLU(),
    
    nn.Upsample(scale_factor=2, mode='nearest'),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 128, (3, 3)),
    nn.ReLU(),
    
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 64, (3, 3)),
    nn.ReLU(),
    
    nn.Upsample(scale_factor=2, mode='nearest'),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 64, (3, 3)),
    nn.ReLU(),

    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 3, (3, 3)),
)


# AdaIN uses torchvision VGG19 features through relu4_1 (index 20).
vgg = vgg19(weights=None)

class AdaIN(nn.Module):

    def __init__(self, encoder, decoder, mixing_weight=1.0):
        super(AdaIN, self).__init__()
        enc_layers = list(encoder.children())
        self.enc_1 = nn.Sequential(*enc_layers[:2])  # input -> relu1_1
        self.enc_2 = nn.Sequential(*enc_layers[2:7])  # relu1_1 -> relu2_1
        self.enc_3 = nn.Sequential(*enc_layers[7:12])  # relu2_1 -> relu3_1
        self.enc_4 = nn.Sequential(*enc_layers[12:21])  # relu3_1 -> relu4_1
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.decoder = decoder
        self.mse_loss = nn.MSELoss()

        # AdaIN using MixStyle
        self.mixstyle = MixStyle(mixing_weight=mixing_weight, eps=1e-5)
        self.mse_loss = nn.MSELoss()

        # Freeze VGG19 Encoder
        # for name in ['enc_1', 'enc_2', 'enc_3', 'enc_4']:
        #     for param in getattr(self, name).parameters():
        #         param.requires_grad = False

        for name in ['enc_1', 'enc_2', 'enc_3', 'enc_4']:
            for param in getattr(self, name).parameters():
                param.requires_grad = False
    

    def encode_with_intermediate(self, x):
        results = []
        x = (x - self.imagenet_mean) / self.imagenet_std

        for i in range(1, 5):
            encoder = getattr(self, f'enc_{i}')
            x = encoder(x)
            results.append(x)

        return results

    def encode(self, x):
        x = (x - self.imagenet_mean) / self.imagenet_std
        for i in range(1, 5):
            encoder = getattr(self, f'enc_{i}')
            x = encoder(x)

        return x

    def calc_content_loss(self, input, target):
        assert input.shape == target.shape
        assert not target.requires_grad

        return self.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert input.shape == target.shape
        assert not target.requires_grad

        input_mean, input_std = self.mixstyle.get_stat(input)
        target_mean, target_std = self.mixstyle.get_stat(target)
        loss_mean = self.mse_loss(input_mean, target_mean)

        loss_std = self.mse_loss(input_std, target_std)

        return loss_mean + loss_std

    def forward(self, content, style, target_indices=None):
        style_feats = self.encode_with_intermediate(style) # Style Features
        content_feat = self.encode(content) # Content Feature (relu4_1)

        
        t = self.mixstyle(content_feat, style_feats[-1], target_indices=target_indices) # AdaIN
        g_t = self.decoder(t) # Decoder
        g_t_feats = self.encode_with_intermediate(g_t) # Generated Image Features

        # Content Loss
        loss_c = self.calc_content_loss(g_t_feats[-1], t)

        # Style Loss
        loss_s = 0.0

        for i in range(4):
            target_feat = style_feats[i]

            if target_indices is not None:
                target_feat = target_feat[target_indices]

            loss_s += self.calc_style_loss(g_t_feats[i], target_feat)

        return loss_c, loss_s
