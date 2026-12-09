"""The gambiarra ink U-Net (scrollprize/ink_paris4_3d_4.8um_gambiarra), adapted to run on native ~9.4 um CT.

The released model is an nnU-Net-style residual-encoder U-Net trained on PHercParis4 at 4.8 um (2.4 um CT pooled 2x).
Its encoder downsamples 2x at stage 1, so from stage 1 on it already works at ~9.6 um. To run it on a ~9.4 um scan:

  * stage 1 keeps its weights but loses its stride (conv1 stride 1, the skip path's average-pool dropped), so stages 1-4
    and decoder stages 0-2 see features at the physical scale they were trained at;
  * stage 0 becomes a full-resolution stem on the native input (its weights adapt during fine-tuning);
  * the decoder stops at native resolution: the last 2x up-convolution and its decoder stage are removed and a new
    1x1x1 head (64 -> 1) reads the ink logit there.

Input (B, 1, n, n, n) native CT normalized to [0, 1]; output (B, 1, n, n, n) ink logits at the same resolution.
The state_dict names match the released checkpoint, so `load_pretrained` loads it strictly before the adaptation.
"""
import torch
import torch.nn as nn

FEATS = [32, 64, 128, 256, 320]
BLOCKS = [1, 2, 2, 2, 2]


class ConvNorm(nn.Module):
    def __init__(self, cin, cout, k=3, stride=1, bias=True):
        super().__init__()
        self.conv = nn.Conv3d(cin, cout, k, stride=stride, padding=k // 2, bias=bias)
        self.norm = nn.InstanceNorm3d(cout, eps=1e-5, affine=True)

    def forward(self, x):
        return self.norm(self.conv(x))


class BasicBlockD(nn.Module):
    """residual block: conv1(stride)+norm+act, conv2+norm, skip = [AvgPool(stride)] + 1x1 conv+norm when the shape changes."""
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = ConvNorm(cin, cout, 3, stride)
        self.conv2 = ConvNorm(cout, cout, 3, 1)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        if stride != 1 or cin != cout:
            ops = [nn.AvgPool3d(stride, stride)] if stride != 1 else []
            ops.append(ConvNorm(cin, cout, 1, 1, bias=False))
            self.skip = nn.Sequential(*ops)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        return self.act(self.conv2(self.act(self.conv1(x))) + self.skip(x))


class Stage(nn.Module):
    def __init__(self, cin, cout, n, stride):
        super().__init__()
        self.blocks = nn.Sequential(*[BasicBlockD(cin if i == 0 else cout, cout, stride if i == 0 else 1) for i in range(n)])

    def forward(self, x):
        return self.blocks(x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        cin, st = 1, []
        for i, (f, n) in enumerate(zip(FEATS, BLOCKS)):
            st.append(Stage(cin, f, n, 1 if i == 0 else 2))
            cin = f
        self.stages = nn.ModuleList(st)

    def forward(self, x):
        skips = []
        for s in self.stages:
            x = s(x)
            skips.append(x)
        return skips


class DecStage(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.convs = nn.Sequential(ConvNorm(cin, cout))
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(self.convs(x))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        rev = FEATS[::-1]
        self.transpconvs = nn.ModuleList([nn.ConvTranspose3d(rev[i], rev[i + 1], 2, 2) for i in range(4)])
        self.stages = nn.ModuleList([DecStage(2 * rev[i + 1], rev[i + 1]) for i in range(4)])


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.ink = nn.Conv3d(FEATS[0], 1, 1)


class GambiarraUNet(nn.Module):
    """the released architecture (4.8 um in, 4.8 um out); only used to hold / load the checkpoint."""
    def __init__(self):
        super().__init__()
        self.shared_encoder = Encoder()
        self.shared_decoder = Decoder()
        self.task_heads = Heads()


class Gambiarra9um(nn.Module):
    """native-resolution variant (see module docstring)."""
    def __init__(self, base=None):
        super().__init__()
        base = base if base is not None else GambiarraUNet()
        self.enc, self.dec = base.shared_encoder, base.shared_decoder
        b0 = self.enc.stages[1].blocks[0]
        b0.conv1.conv.stride = (1, 1, 1)
        b0.skip = nn.Sequential(b0.skip[1])                      # drop the AvgPool, keep the 1x1 conv + norm
        del self.dec.transpconvs[3], self.dec.stages[3]          # stop the decoder at native resolution
        self.head = nn.Conv3d(FEATS[1], 1, 1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        skips = self.enc(x)
        x = skips[-1]
        for i in range(len(self.dec.stages)):
            x = self.dec.stages[i](torch.cat([self.dec.transpconvs[i](x), skips[-(i + 2)]], 1))
        return self.head(x)


def load_pretrained(weights_path):
    """Gambiarra9um initialised from the released 4.8 um checkpoint (strict load; only the new head is random)."""
    from safetensors.torch import load_file
    base = GambiarraUNet()
    base.load_state_dict(load_file(str(weights_path)), strict=True)
    return Gambiarra9um(base)
