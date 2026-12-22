import timm
import torch
import torch.nn.functional as F


class Backbone:
    def __init__(self, name, short=960, normalise=True):
        self.short, self.normalise = short, normalise
        self.is_vit = name.startswith("vit")
        if self.is_vit:
            self.model = timm.create_model(name, pretrained=True, dynamic_img_size=True, num_classes=0)
            self.stride = self.model.patch_embed.patch_size[0]
        else:
            strides = timm.create_model(name, features_only=True).feature_info.reduction()
            self.model = timm.create_model(name, pretrained=True, features_only=True, out_indices=(strides.index(16),))
            self.stride = 16
        self.multiple = 32 if "hiera" in name else self.stride
        self.model.eval().cuda()
        cfg = self.model.pretrained_cfg
        self.mean = torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, frames, batch=4):
        H, W = frames.shape[1:3]
        size = [int(round(s * self.short / min(H, W) / self.multiple)) * self.multiple for s in (H, W)]
        h, w = (s // self.stride for s in size)
        out = []
        for chunk in torch.from_numpy(frames).split(batch):
            x = chunk.cuda().permute(0, 3, 1, 2).float() / 255
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = (x - self.mean) / self.std
                if self.is_vit:
                    f = self.model.forward_features(x)[:, self.model.num_prefix_tokens:]
                else:
                    f = self.model(x)[-1].flatten(2).transpose(1, 2)
            f = f.float().half()
            out.append(F.normalize(f.float(), dim=-1).half() if self.normalise else f)
        return torch.cat(out), h, w


def window_mask(h, w, radius):
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    y, x = y.flatten().cuda(), x.flatten().cuda()
    return ((y[:, None] - y).abs() <= radius) & ((x[:, None] - x).abs() <= radius)


def context(t, n_last):
    return [0, *range(max(1, t - n_last), t)]


def find_neighbours(f, h, w, n_last=15, k=10, radius=36, temp=0.1):
    P, C = f.shape[1:]
    mask = window_mask(h, w, radius)
    neighbours = [None]
    for t in range(1, len(f)):
        memory = f[context(t, n_last)].reshape(-1, C)
        parts = []
        for query, near in zip(f[t].split(2048), mask.split(2048)):
            cos = (query @ memory.T).float().view(len(query), -1, P)
            cos = cos.masked_fill(~near[:, None], -2).view(len(query), -1)
            parts.append(cos.topk(k, dim=1))
        cos, index = (torch.cat(p) for p in zip(*parts))
        weight = torch.exp((cos - 1) / temp) * (cos > -1.5)
        neighbours.append((index, weight / weight.sum(1, keepdim=True)))
    return neighbours


def propagate(posteriors, neighbours, t, n_last):
    index, weight = neighbours[t]
    labels = torch.cat([posteriors[c] for c in context(t, n_last)], dim=1)
    return (labels[:, index] * weight).sum(-1)


def gram(X, Y, beta=0.25):
    weight = (Y / Y.sum(0).clamp_min(1) ** beta).sum(1, keepdim=True)
    weight = weight * (len(Y) / weight.sum())
    return (X * weight).T @ X, (X * weight).T @ Y


def ridge(G, B, lam=1e-3):
    return torch.linalg.solve(G + lam * G.trace() / len(G) * torch.eye(len(G), device=G.device), B)


def class_scale(X0, p0, W):
    scores, label = X0 @ W, p0.argmax(0)
    means = [scores[label == c, c].mean() if (label == c).any() else scores.new_tensor(1.0) for c in range(len(p0))]
    return torch.stack(means).clamp_min(1e-3)[:, None]


def knn(f, p0, neighbours, n_last=15):
    p = [p0]
    for t in range(1, len(f)):
        p.append(propagate(p, neighbours, t, n_last))
    return torch.stack(p)


def mirra(f, p0, neighbours, n_last=15, lam=1e-3, gamma=2, update=5, confidence=0.9, beta=0.25,
          calibrate=True, propagation=True):
    X0 = f[0].float()
    G, B = gram(X0, p0.T, beta)
    W = ridge(G, B, lam)
    scale = class_scale(X0, p0, W) if calibrate else 1
    p = [p0]
    for t in range(1, len(f)):
        X = f[t].float()
        appearance = (X @ W).T.clamp_min(1e-3) / scale
        fused = appearance ** gamma
        if propagation:
            fused = fused * propagate(p, neighbours, t, n_last)
        p.append(fused / fused.sum(0, keepdim=True).clamp_min(1e-30))
        sure = p[t].amax(0) > confidence
        if update and t % update == 0 and sure.sum() > 10:
            dG, dB = gram(X[sure], F.one_hot(p[t].argmax(0)[sure], len(p0)).float(), beta)
            G, B = G + dG, B + dB
            W = ridge(G, B, lam)
            scale = class_scale(X0, p0, W) if calibrate else 1
    return torch.stack(p)


def refine(frames, U, lam=1.0, sigma=0.05, steps=100):
    image = torch.from_numpy(frames).cuda().permute(0, 3, 1, 2).float() / 255
    H, W = image.shape[-2:]
    first, second = U.topk(2, dim=1).values.unbind(1)
    theta = lam * (first - second).clamp(0, 1)[:, None] ** 2 + 1e-4
    diagonal, edges = theta.clone(), []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        p = (..., slice(0, H - dy), slice(max(-dx, 0), W - max(dx, 0)))
        q = (..., slice(dy, H), slice(max(dx, 0), W - max(-dx, 0)))
        distance = ((image[p] - image[q]) ** 2).sum(1, keepdim=True)
        weight = torch.exp(-distance / (2 * sigma ** 2)) / (1.4142 if dy and dx else 1)
        diagonal[p] += weight
        diagonal[q] += weight
        edges.append((p, q, weight))

    def apply(M):
        out = diagonal * M
        for p, q, weight in edges:
            out[p].addcmul_(weight, M[q], value=-1)
            out[q].addcmul_(weight, M[p], value=-1)
        return out

    def dot(a, b):
        return torch.einsum("tchw,tchw->t", a, b)[:, None, None, None]

    M = U.clone()
    residual = theta * U - apply(M)
    z = residual / diagonal
    direction, rz = z.clone(), dot(residual, z)
    for _ in range(steps):
        curvature = apply(direction)
        step = rz / dot(direction, curvature).clamp_min(1e-30)
        M.addcmul_(step, direction)
        residual.addcmul_(step, curvature, value=-1)
        torch.div(residual, diagonal, out=z)
        rz, rz_old = dot(residual, z), rz
        direction.mul_(rz / rz_old.clamp_min(1e-30)).add_(z)
    return M


def to_masks(p, frames, h, w, refined=True, batch=12):
    masks = []
    for s in range(0, len(p), batch):
        U = p[s:s + batch].unflatten(-1, (h, w))
        U = F.interpolate(U, size=frames.shape[1:3], mode="bilinear", align_corners=False)
        low, high = U.amin((2, 3), keepdim=True), U.amax((2, 3), keepdim=True)
        U = torch.where(high > 0, (U - low) / (high - low + 1e-12), U)
        if refined:
            U = refine(frames[s:s + batch], U / U.sum(1, keepdim=True).clamp_min(1e-6))
        masks.append(U.argmax(1).byte().cpu())
    return torch.cat(masks).numpy()
