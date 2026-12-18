# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch>=2.4", "transformers", "numpy", "onnx", "onnxsim>=0.4", "onnxruntime", "pillow"]
# ///
"""Depth Anything V2 Small, rebuilt for the RVC2 (Myriad X) with the same weights, exported to ONNX.

    uv run export.py --size 182x238 [--gelu erf|tanh|sigmoid] [--check 'images/*.jpg']

Why a rebuild: the RVC2's compiler turns a Linear applied to a token sequence [1, N, C] into a Gemm
that runs on the SHAVE vector cores. That is slow (one ViT-S layer's MLP: 86 ms at 222 tokens, its
attention: 52 ms) and the whole model crashed the device. Here the tokens stay [1, 384, 1, N] from
the patch embedding on:
  - every Linear is a 1x1 conv, which the neural compute engine runs (MLP 5 ms, attention 12 ms);
  - LayerNorm is taken over dim 1;
  - the 6 attention heads are reshapes of the channel axis;
  - the position embedding is interpolated once, for this input size, and stored as a constant.
Layers 3, 6, 9 and 12 go through the final LayerNorm, drop the CLS token and enter the original
DPT neck and head as [1, 384, gh, gw] maps.

--gelu erf is exact and costs nothing extra on the device. tanh is 0.4% off; sigmoid (x*sigmoid(1.702x)) is 25% off.
--check compares the rebuilt model with the original on the images given and prints the worst
difference relative to the output's peak.
Height and width must be multiples of 14. Output: dam_<H>x<W>_<gelu>.onnx, input "image"
[1, 3, H, W] (ImageNet-normalised RGB), output "disparity" [1, H, W] (relative inverse depth).
--u8bgr: dam_<H>x<W>_<gelu>_u8bgr.onnx with input "bgr", raw BGR 0..255 planar, as an OAK camera's
BGR888p frames come; the normalisation is done inside the model. (Model Optimizer's --mean_values/
--scale_values would fold the 1/58 scale into the patch conv's weights instead, pushing 49% of them
under fp16's smallest normal number; the Myriad flushes those to zero and the output is garbage.)
"""
import argparse, collections, glob
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

ap = argparse.ArgumentParser()
ap.add_argument("--size", default="182x238", help="HxW, multiples of 14")
ap.add_argument("--gelu", default="erf", choices=["erf", "tanh", "sigmoid"])
ap.add_argument("--check", default="", help="glob of images to compare the rebuild with the original on")
ap.add_argument("--u8bgr", action="store_true", help="take raw BGR 0..255 (a camera's BGR888p frames); normalise inside the model")
ap.add_argument("--no-export", action="store_true")
a = ap.parse_args()
H, W = map(int, a.size.split("x"))
assert H % 14 == 0 and W % 14 == 0, "height and width must be multiples of 14"
gh, gw = H // 14, W // 14; N = gh * gw + 1
R = "depth-anything/Depth-Anything-V2-Small-hf"
ref = AutoModelForDepthEstimation.from_pretrained(R, attn_implementation="eager").eval().requires_grad_(False)
cfg = ref.config.backbone_config
C, HEADS = cfg.hidden_size, cfg.num_attention_heads; D = C // HEADS
assert ref.config.backbone_config.out_indices == [3, 6, 9, 12]
emb = ref.backbone.embeddings


def conv1x1(lin):
    c = torch.nn.Conv2d(lin.in_features, lin.out_features, 1)
    c.weight.data = lin.weight.data[:, :, None, None].clone(); c.bias.data = lin.bias.data.clone()
    return c


def chan(v):  # (C,) -> (1, C, 1, 1)
    return v.detach().clone()[None, :, None, None]


class LN(torch.nn.Module):
    def __init__(self, ln):
        super().__init__(); self.w = torch.nn.Parameter(chan(ln.weight)); self.b = torch.nn.Parameter(chan(ln.bias)); self.eps = ln.eps
    def forward(self, x):
        c = x - x.mean(1, keepdim=True)
        return c / torch.sqrt((c * c).mean(1, keepdim=True) + self.eps) * self.w + self.b


def gelu(h):
    if a.gelu == "sigmoid": return h * torch.sigmoid(1.702 * h)
    if a.gelu == "tanh": return torch.nn.functional.gelu(h, approximate="tanh")
    return torch.nn.functional.gelu(h)


class Block(torch.nn.Module):
    def __init__(self, L):
        super().__init__()
        self.n1, self.n2 = LN(L.norm1), LN(L.norm2)
        at = L.attention
        self.q, self.k, self.v, self.o = (conv1x1(at.q_proj), conv1x1(at.k_proj), conv1x1(at.v_proj), conv1x1(at.o_proj))
        self.fc1, self.fc2 = conv1x1(L.mlp.fc1), conv1x1(L.mlp.fc2)
        self.ls1 = torch.nn.Parameter(chan(L.layer_scale1.lambda1)); self.ls2 = torch.nn.Parameter(chan(L.layer_scale2.lambda1))
    def forward(self, x):
        h = self.n1(x)
        q = self.q(h).reshape(HEADS, D, N) * D ** -0.5; k = self.k(h).reshape(HEADS, D, N); v = self.v(h).reshape(HEADS, D, N)
        att = torch.softmax(torch.matmul(q.transpose(1, 2), k), dim=-1)
        x = x + self.ls1 * self.o(torch.matmul(v, att.transpose(1, 2)).reshape(1, C, 1, N))
        return x + self.ls2 * self.fc2(gelu(self.fc1(self.n2(x))))


class DAMyriad(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = emb.patch_embeddings.projection
        if a.u8bgr:  # BGR order: permute the patch conv's input channels (exact)
            self.patch = torch.nn.Conv2d(3, C, 14, 14)
            self.patch.weight.data = emb.patch_embeddings.projection.weight.data[:, [2, 1, 0]].clone()
            self.patch.bias.data = emb.patch_embeddings.projection.bias.data.clone()
            self.mean = torch.nn.Parameter(torch.tensor([0.406, 0.456, 0.485])[None, :, None, None] * 255)
            self.inv_std = torch.nn.Parameter(1 / (torch.tensor([0.225, 0.224, 0.229])[None, :, None, None] * 255))
        with torch.no_grad():
            pos = emb.interpolate_pos_encoding(torch.zeros(1, N, C), H, W)  # [1, N, C]
        self.cls_pos = torch.nn.Parameter((emb.cls_token[0, 0] + pos[0, 0])[None, :, None, None].clone())
        self.pos = torch.nn.Parameter(pos[0, 1:].T.reshape(1, C, 1, N - 1).clone())
        self.blocks = torch.nn.ModuleList(Block(L) for L in ref.backbone.encoder.layer)
        self.norm = LN(ref.backbone.layernorm)
        self.neck, self.head = ref.neck, ref.head
    def forward(self, img):
        if a.u8bgr:
            # The clamp is a no-op (normalised pixels stay within +-2.7). It stops the compiler folding
            # the 1/58 into the patch conv's weights, half of which would then flush to zero.
            img = torch.clamp((img - self.mean) * self.inv_std, -8, 8)
        x = self.patch(img).reshape(1, C, 1, N - 1) + self.pos
        x = torch.cat([self.cls_pos, x], dim=3)
        maps = []
        for i, b in enumerate(self.blocks):
            x = b(x)
            if i + 1 in (3, 6, 9, 12):
                maps.append(self.norm(x)[:, :, :, 1:].reshape(1, C, gh, gw))
        feats = [self.neck.reassemble_stage.layers[i](m) for i, m in enumerate(maps)]
        feats = [self.neck.convs[i](f) for i, f in enumerate(feats)]
        return self.head(self.neck.fusion_stage(feats), gh, gw)


net = DAMyriad().eval().requires_grad_(False)
if a.check:
    from PIL import Image
    proc = AutoImageProcessor.from_pretrained(R)
    worst = []
    for f in sorted(glob.glob(a.check)):
        x = proc(images=Image.open(f).convert("RGB").resize((W, H), Image.BICUBIC), return_tensors="pt", do_resize=False)["pixel_values"]
        xi = torch.from_numpy(np.asarray(Image.open(f).convert("RGB").resize((W, H), Image.BICUBIC), np.float32)[:, :, ::-1].copy()).permute(2, 0, 1)[None] if a.u8bgr else x
        with torch.no_grad():
            r = ref(pixel_values=x).predicted_depth; o = net(xi)
        worst.append(((o - r).abs().max() / r.abs().max()).item())
    if not worst: raise SystemExit(f"no images match {a.check!r}")
    print(f"gelu {a.gelu}: worst |rebuild - original| / peak over {len(worst)} images: {max(worst):.2e} (median {np.median(worst):.2e})")
if not a.no_export:
    import onnx, onnxsim
    out = f"dam_{H}x{W}_{a.gelu}{'_u8bgr' if a.u8bgr else ''}.onnx"
    torch.onnx.export(net, (torch.randn(1, 3, H, W),), out, opset_version=12, input_names=["bgr" if a.u8bgr else "image"], output_names=["disparity"], dynamo=False)
    m, ok = onnxsim.simplify(onnx.load(out)); assert ok; onnx.save(m, out)
    print(out, dict(sorted(collections.Counter(n.op_type for n in m.graph.node).items(), key=lambda kv: -kv[1])))
