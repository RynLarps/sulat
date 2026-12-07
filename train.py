# trains a tiny cnn on mnist and saves the weights as json for the browser
import gzip, json, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

data = sys.argv[1] if len(sys.argv) > 1 else "mnist"
def load(name, imgs):
    with gzip.open(f"{data}/{name}.gz") as f:
        b = f.read()
    return np.frombuffer(b, np.uint8, offset=16 if imgs else 8)

Xtr = torch.tensor(load("train-images-idx3-ubyte", 1).reshape(-1, 1, 28, 28) / 255., dtype=torch.float32)
ytr = torch.tensor(load("train-labels-idx1-ubyte", 0), dtype=torch.long)
Xte = torch.tensor(load("t10k-images-idx3-ubyte", 1).reshape(-1, 1, 28, 28) / 255., dtype=torch.float32)
yte = torch.tensor(load("t10k-labels-idx1-ubyte", 0), dtype=torch.long)

class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.c1 = nn.Conv2d(1, 8, 3, padding=1)    # 28x28 -> pool -> 14x14
        s.c2 = nn.Conv2d(8, 16, 3, padding=1)   # 14x14 -> pool -> 7x7
        s.fc = nn.Linear(16 * 7 * 7, 10)
    def forward(s, x):
        x = F.max_pool2d(F.relu(s.c1(x)), 2)
        x = F.max_pool2d(F.relu(s.c2(x)), 2)
        return s.fc(x.flatten(1))

def jiggle(x):
    # small random shifts / rotations / zooms so it copes with messy mouse drawings
    n = x.shape[0]
    a = (torch.rand(n) - .5) * 0.5          # about +-14 degrees
    s = 1 + (torch.rand(n) - .5) * 0.3      # zoom 0.85-1.15
    t = (torch.rand(n, 2) - .5) * 0.2       # shift ~ +-3 px
    th = torch.zeros(n, 2, 3)
    th[:, 0, 0] = torch.cos(a) / s; th[:, 0, 1] = -torch.sin(a) / s
    th[:, 1, 0] = torch.sin(a) / s; th[:, 1, 1] = torch.cos(a) / s
    th[:, :, 2] = t
    g = F.affine_grid(th, x.shape, align_corners=False)
    return F.grid_sample(x, g, align_corners=False)

torch.manual_seed(0)
net = Net()
print("params:", sum(p.numel() for p in net.parameters()))
opt = torch.optim.Adam(net.parameters(), 2e-3)
EPOCHS = 8
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=EPOCHS * (len(Xtr) // 128 + 1))
for ep in range(EPOCHS):
    net.train()
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 128):
        idx = perm[i:i + 128]
        loss = F.cross_entropy(net(jiggle(Xtr[idx])), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        acc = (net(Xte).argmax(1) == yte).float().mean().item()
    print(f"epoch {ep + 1}: test accuracy {acc:.4f}")

r = lambda t: [round(v, 5) for v in t.detach().flatten().tolist()]
json.dump({"acc": round(acc, 4),
           "c1w": r(net.c1.weight), "c1b": r(net.c1.bias),
           "c2w": r(net.c2.weight), "c2b": r(net.c2.bias),
           "fcw": r(net.fc.weight), "fcb": r(net.fc.bias)},
          open("docs/weights.json", "w"))
# a few test digits so the js forward pass can be checked against pytorch
with torch.no_grad():
    json.dump({"x": [r(Xte[i]) for i in range(20)], "logits": [r(l) for l in net(Xte[:20])]}, open("check.json", "w"))
print("saved docs/weights.json")
