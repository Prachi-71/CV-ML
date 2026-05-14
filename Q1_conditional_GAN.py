"""
Q1 - Conditional GAN for Synthetic Eye Image Generation
========================================================
Conditioning Mechanism:
  - A label (0 = Open, 1 = Closed) is embedded via nn.Embedding and
    concatenated with the latent noise vector fed into the Generator.
  - The Discriminator receives the image AND a one-hot label map
    (broadcast as extra channels) so it can distinguish real/fake
    per-class.  This is the standard cGAN (Mirza & Osindero, 2014)
    approach.

Dataset layout expected:
  Blink Detection Dataset/
      Open/    *.jpg
      Closed/  *.jpg

Run:  python Q1_conditional_GAN.py
Outputs saved to:  gan_output/
"""

import os, random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image

# ─────────────────────────── CONFIG ───────────────────────────
DATASET_DIR   = "Blink Detection Dataset"   # adjust if needed
OUTPUT_DIR    = "gan_output"
IMG_SIZE      = 32          # resize to 32×32 for fast training
LATENT_DIM    = 100
N_CLASSES     = 2           # 0 = Open, 1 = Closed
EMBED_DIM     = 10
BATCH_SIZE    = 128
NUM_EPOCHS    = 100         # increase for better quality (200-300 recommended)
LR            = 0.0002
BETA1, BETA2  = 0.5, 0.999
SAMPLES_EACH  = 10          # images to generate per class
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Using device: {DEVICE}")

# ─────────────────────────── DATASET ──────────────────────────
class EyeDataset(Dataset):
    def __init__(self, root, transform=None):
        self.samples, self.labels = [], []
        for lbl, cls in enumerate(["Open", "Closed"]):
            folder = os.path.join(root, cls)
            files  = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg','.png'))]
            # Use a random subset of 5000 per class for speed
            random.shuffle(files)
            files = files[:5000]
            for f in files:
                self.samples.append(os.path.join(folder, f))
                self.labels.append(lbl)
        self.transform = transform

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        img = Image.open(self.samples[idx]).convert("L")   # grayscale
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])      # [-1, 1]
])

dataset    = EyeDataset(DATASET_DIR, transform)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=0, drop_last=True)
print(f"Dataset size: {len(dataset)} images")

# ────────────────────── GENERATOR ─────────────────────────────
# Conditioning: label is embedded → concatenated with noise z
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.label_emb = nn.Embedding(N_CLASSES, EMBED_DIM)
        in_dim = LATENT_DIM + EMBED_DIM

        self.net = nn.Sequential(
            # in_dim → 256 → 4×4
            nn.Linear(in_dim, 256 * 4 * 4),
            nn.BatchNorm1d(256 * 4 * 4),
            nn.ReLU(True),
            nn.Unflatten(1, (256, 4, 4)),

            # 4×4 → 8×8
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            # 8×8 → 16×16
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            # 16×16 → 32×32
            nn.ConvTranspose2d(64, 1, 4, 2, 1),
            nn.Tanh()           # output in [-1, 1]
        )

    def forward(self, z, labels):
        e   = self.label_emb(labels)        # [B, EMBED_DIM]
        inp = torch.cat([z, e], dim=1)      # [B, LATENT_DIM+EMBED_DIM]
        return self.net(inp)

# ────────────────────── DISCRIMINATOR ─────────────────────────
# Conditioning: one-hot label is broadcast as extra image channel
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        # 1 (image) + N_CLASSES (label map) = 3 input channels
        self.net = nn.Sequential(
            nn.Conv2d(1 + N_CLASSES, 64, 4, 2, 1),     # 32→16
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(64, 128, 4, 2, 1),                # 16→8
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(128, 256, 4, 2, 1),               # 8→4
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, True),

            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 1),
            nn.Sigmoid()
        )

    def forward(self, imgs, labels):
        # build one-hot label map the same spatial size as image
        B = imgs.size(0)
        one_hot = torch.zeros(B, N_CLASSES, IMG_SIZE, IMG_SIZE, device=imgs.device)
        one_hot[torch.arange(B), labels] = 1.0
        x = torch.cat([imgs, one_hot], dim=1)   # [B, 1+N_CLASSES, H, W]
        return self.net(x)

# ───────────────────── INIT & OPTIMISERS ──────────────────────
def weights_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(m.weight, 0.0, 0.02)

G = Generator().to(DEVICE);       G.apply(weights_init)
D = Discriminator().to(DEVICE);   D.apply(weights_init)

opt_G = optim.Adam(G.parameters(), lr=LR, betas=(BETA1, BETA2))
opt_D = optim.Adam(D.parameters(), lr=LR, betas=(BETA1, BETA2))
criterion = nn.BCELoss()

# ───────────────────────── TRAINING ───────────────────────────
print(f"\nTraining cGAN for {NUM_EPOCHS} epochs …")
for epoch in range(1, NUM_EPOCHS + 1):
    g_losses, d_losses = [], []

    for real_imgs, real_labels in dataloader:
        real_imgs   = real_imgs.to(DEVICE)
        real_labels = real_labels.to(DEVICE)
        B = real_imgs.size(0)

        real_tgt = torch.ones(B, 1, device=DEVICE) * 0.9   # label smoothing
        fake_tgt = torch.zeros(B, 1, device=DEVICE)

        # ── Train Discriminator ──
        D.zero_grad()
        z          = torch.randn(B, LATENT_DIM, device=DEVICE)
        fake_labels = torch.randint(0, N_CLASSES, (B,), device=DEVICE)
        fake_imgs  = G(z, fake_labels).detach()

        loss_D = (criterion(D(real_imgs, real_labels), real_tgt) +
                  criterion(D(fake_imgs, fake_labels), fake_tgt))
        loss_D.backward(); opt_D.step()

        # ── Train Generator ──
        G.zero_grad()
        z          = torch.randn(B, LATENT_DIM, device=DEVICE)
        fake_labels = torch.randint(0, N_CLASSES, (B,), device=DEVICE)
        fake_imgs  = G(z, fake_labels)

        loss_G = criterion(D(fake_imgs, fake_labels),
                           torch.ones(B, 1, device=DEVICE))
        loss_G.backward(); opt_G.step()

        g_losses.append(loss_G.item())
        d_losses.append(loss_D.item())

    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch [{epoch:3d}/{NUM_EPOCHS}]  "
              f"D_loss={np.mean(d_losses):.4f}  G_loss={np.mean(g_losses):.4f}")

print("\nTraining complete. Generating samples …")

# ─────────────────── GENERATE SAMPLES ─────────────────────────
# Labels: 0 = Open, 1 = Closed
CLASS_NAMES = {0: "Open", 1: "Closed"}

G.eval()
with torch.no_grad():
    for cls_id, cls_name in CLASS_NAMES.items():
        os.makedirs(os.path.join(OUTPUT_DIR, cls_name), exist_ok=True)
        z      = torch.randn(SAMPLES_EACH, LATENT_DIM, device=DEVICE)
        labels = torch.full((SAMPLES_EACH,), cls_id, dtype=torch.long, device=DEVICE)
        imgs   = G(z, labels)                  # [-1,1]
        imgs   = (imgs + 1) / 2.0              # [0,1]

        for i, img in enumerate(imgs):
            path = os.path.join(OUTPUT_DIR, cls_name, f"{cls_name}_{i+1:02d}.png")
            save_image(img, path)
            print(f"  Saved: {path}")

        # also save a grid
        grid_path = os.path.join(OUTPUT_DIR, f"{cls_name}_grid.png")
        save_image(imgs, grid_path, nrow=5, padding=2)
        print(f"  Grid : {grid_path}")

print(f"\n✓ Done.  All images saved to '{OUTPUT_DIR}/'")
print(f"  Open   images : {OUTPUT_DIR}/Open/")
print(f"  Closed images : {OUTPUT_DIR}/Closed/")
print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  CONDITIONING MECHANISM EXPLAINED
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Generator  : The class label (0=Open / 1=Closed) is
               passed through nn.Embedding(2, 10) to
               produce a dense 10-D vector. This vector
               is concatenated with the 100-D Gaussian
               noise z before the first linear layer,
               so every layer of synthesis is aware of
               which class is being generated.

  Discriminator : A one-hot label map of shape
               [B, 2, 32, 32] is broadcast (all pixels
               equal) and concatenated along the channel
               axis with the image.  The discriminator
               thus judges "is this image real AND does
               it match its claimed class?", which
               forces the Generator to learn
               class-consistent structure.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")
