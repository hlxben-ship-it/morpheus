"""Token orders of a latent video grid (t, h, w): raster index of the token that comes n-th."""
import torch


def hilbert(cols, bits):
    """Skilling's transform: integer axes -> position on the Hilbert curve."""
    X = [c.clone() for c in cols]; n = len(X); M = 1 << (bits - 1); Q = M
    while Q > 1:
        P = Q - 1
        for i in range(n):
            hit = (X[i] & Q) > 0
            if i == 0: X[0] = torch.where(hit, X[0] ^ P, X[0])
            else:
                t = (X[0] ^ X[i]) & P
                X[0], X[i] = torch.where(hit, X[0] ^ P, X[0] ^ t), torch.where(hit, X[i], X[i] ^ t)
        Q >>= 1
    for i in range(1, n): X[i] = X[i] ^ X[i - 1]
    t = torch.zeros_like(X[0]); Q = M
    while Q > 1: t = torch.where((X[n - 1] & Q) > 0, t ^ (Q - 1), t); Q >>= 1
    X = [x ^ t for x in X]; k = torch.zeros_like(X[0])
    for b in range(bits - 1, -1, -1):
        for x in X: k = (k << 1) | ((x >> b) & 1)
    return k


def video_order(nt, nh, nw, kind):
    t, h, w = (x.reshape(-1) for x in torch.meshgrid(torch.arange(nt), torch.arange(nh), torch.arange(nw), indexing="ij"))
    if kind == "raster": return torch.arange(nt * nh * nw)
    if kind == "hilbert": return torch.argsort(hilbert([t, h, w], max(nt, nh, nw).bit_length()))
    a, b, c = (int(x) for x in kind.split("x"))
    return torch.argsort((t // a) * 10**10 + (h // b) * 10**8 + (w // c) * 10**6 + (t % a) * 10**4 + (h % b) * 100 + (w % c))


if __name__ == "__main__":
    for kind in ("hilbert", "4x4x4", "1x8x8"):
        o = video_order(8, 8, 8, kind); assert torch.equal(o.sort().values, torch.arange(512))
        c = torch.stack((o // 64, o // 8 % 8, o % 8)); s = (c[:, 1:] - c[:, :-1]).abs().sum(0); print(kind, "max step", int(s.max()), "mean", float(s.float().mean()))
