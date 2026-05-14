"""
Q1 - Conditional GAN for Eye Image Generation
=============================================
Trains a cGAN on the blink detection dataset to generate
synthetic images of open and closed eyes.

Conditioning Mechanism:
  - Generator: class label is embedded into a dense vector and
    concatenated with the noise vector before the first linear layer.
  - Discriminator: class label is embedded and projected to a
    per-pixel bias that is added to the feature map (projection discriminator).
  This lets both networks "know" which class they are working with.

Dataset expected layout:
  dataset/
    open/   -> images of open eyes
    closed/ -> images of closed eyes

Usage:
  pip install torch torchvision pillow matplotlib
  python q1_conditional_gan.py
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ──────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ──────────────────────────────────────────────
# Hyper-parameters  (tweak freely)
# ──────────────────────────────────────────────
IMG_SIZE    = 64       # resize all eye crops to 64×64
CHANNELS    = 1        # grayscale; change to 3 if your dataset is RGB
LATENT_DIM  = 100      # noise vector size
EMBED_DIM   = 50       # label embedding dimension
NUM_CLASSES = 2        # 0 = closed, 1 = open
BATCH_SIZE  = 64
NUM_EPOCHS  = 100      # increase to 200+ for sharper results
LR          = 0.0002
BETA1       = 0.5
DATASET_DIR = "dataset"          # change to your actual path
OUTPUT_DIR  = "generated_images"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "open"),   exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "closed"), exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────
class EyeDataset(Dataset):
    """Loads open/closed eye images from two sub-folders."""

    LABEL_MAP = {"closed": 0, "open": 1}

    def __init__(self, root, transform=None):
        self.samples   = []
        self.transform = transform

        for class_name, label in self.LABEL_MAP.items():
            folder = os.path.join(root, class_name)
            if not os.path.isdir(folder):
                print(f"[WARNING] Folder not found: {folder}")
                continue
            for fname in os.listdir(folder):
                if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    self.samples.append((os.path.join(folder, fname), label))

        print(f"Loaded {len(self.samples)} images total.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("L" if CHANNELS == 1 else "RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.long)


transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * CHANNELS, [0.5] * CHANNELS),
])

dataset    = EyeDataset(DATASET_DIR, transform=transform)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)


# ──────────────────────────────────────────────
# Model definitions
# ──────────────────────────────────────────────
class Generator(nn.Module):
    """
    Takes a noise vector z and a class label, produces a 64×64 image.
    Conditioning: label embedding is concatenated to z before any layer.
    """

    def __init__(self):
        super().__init__()
        self.label_embed = nn.Embedding(NUM_CLASSES, EMBED_DIM)

        input_dim = LATENT_DIM + EMBED_DIM

        self.model = nn.Sequential(
            # Project and reshape
            nn.Linear(input_dim, 256 * 4 * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # Unflatten happens in forward()

            # Upsample 4→8
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # 8→16
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # 16→32
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # 32→64
            nn.ConvTranspose2d(32, CHANNELS, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, z, labels):
        label_vec  = self.label_embed(labels)          # (B, EMBED_DIM)
        x          = torch.cat([z, label_vec], dim=1)  # (B, LATENT_DIM+EMBED_DIM)
        x          = self.model[0](x)                  # linear
        x          = self.model[1](x)                  # activation
        x          = x.view(-1, 256, 4, 4)             # reshape to spatial
        for layer in self.model[2:]:                   # conv layers
            x = layer(x)
        return x


class Discriminator(nn.Module):
    """
    Takes a real/fake image and a class label, outputs a real/fake score.
    Conditioning: projection discriminator — inner product of penultimate
    feature vector with label embedding added to the scalar output.
    """

    def __init__(self):
        super().__init__()
        self.label_embed = nn.Embedding(NUM_CLASSES, IMG_SIZE * IMG_SIZE * CHANNELS)

        self.features = nn.Sequential(
            # 64→32
            nn.Conv2d(CHANNELS, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            # 32→16
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            # 16→8
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # 8→4
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 1),
        )

    def forward(self, img, labels):
        feat  = self.features(img)                              # (B,256,4,4)
        score = self.classifier(feat)                          # (B,1)

        # Projection conditioning
        img_flat    = img.view(img.size(0), -1)                # (B, C*H*W)
        label_proj  = self.label_embed(labels)                 # (B, C*H*W)
        proj_score  = (img_flat * label_proj).sum(dim=1, keepdim=True)

        return score + proj_score


# ──────────────────────────────────────────────
# Weight initialisation (DCGAN style)
# ──────────────────────────────────────────────
def weights_init(m):
    name = m.__class__.__name__
    if "Conv" in name:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in name:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


G = Generator().to(DEVICE)
D = Discriminator().to(DEVICE)
G.apply(weights_init)
D.apply(weights_init)

criterion = nn.BCEWithLogitsLoss()
opt_G     = optim.Adam(G.parameters(), lr=LR, betas=(BETA1, 0.999))
opt_D     = optim.Adam(D.parameters(), lr=LR, betas=(BETA1, 0.999))

# Fixed noise for monitoring training progress
fixed_noise  = torch.randn(20, LATENT_DIM, device=DEVICE)
fixed_labels = torch.tensor([0]*10 + [1]*10, device=DEVICE)   # 10 closed, 10 open


# ──────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────
print("\n── Starting cGAN training ──\n")

g_losses, d_losses = [], []

for epoch in range(1, NUM_EPOCHS + 1):
    epoch_g, epoch_d = 0.0, 0.0

    for real_imgs, real_labels in dataloader:
        real_imgs   = real_imgs.to(DEVICE)
        real_labels = real_labels.to(DEVICE)
        bsz         = real_imgs.size(0)

        real_target = torch.ones(bsz,  1, device=DEVICE)
        fake_target = torch.zeros(bsz, 1, device=DEVICE)

        # ── Train Discriminator ──────────────────
        D.zero_grad()

        # Real images
        pred_real = D(real_imgs, real_labels)
        loss_real = criterion(pred_real, real_target)

        # Fake images
        z           = torch.randn(bsz, LATENT_DIM, device=DEVICE)
        fake_labels = torch.randint(0, NUM_CLASSES, (bsz,), device=DEVICE)
        fake_imgs   = G(z, fake_labels).detach()
        pred_fake   = D(fake_imgs, fake_labels)
        loss_fake   = criterion(pred_fake, fake_target)

        d_loss = (loss_real + loss_fake) / 2
        d_loss.backward()
        opt_D.step()

        # ── Train Generator ──────────────────────
        G.zero_grad()

        z           = torch.randn(bsz, LATENT_DIM, device=DEVICE)
        fake_labels = torch.randint(0, NUM_CLASSES, (bsz,), device=DEVICE)
        fake_imgs   = G(z, fake_labels)
        pred_fake   = D(fake_imgs, fake_labels)
        g_loss      = criterion(pred_fake, real_target)   # G wants D to say real

        g_loss.backward()
        opt_G.step()

        epoch_g += g_loss.item()
        epoch_d += d_loss.item()

    g_losses.append(epoch_g / len(dataloader))
    d_losses.append(epoch_d / len(dataloader))

    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch [{epoch:3d}/{NUM_EPOCHS}]  "
              f"D_loss: {d_losses[-1]:.4f}  G_loss: {g_losses[-1]:.4f}")

        # Save a monitoring grid every 10 epochs
        with torch.no_grad():
            sample = G(fixed_noise, fixed_labels)
        monitor_path = os.path.join(OUTPUT_DIR, f"progress_epoch_{epoch:03d}.png")
        save_image(sample, monitor_path, nrow=10, normalize=True)

print("\nTraining complete.\n")


# ──────────────────────────────────────────────
# Save model weights
# ──────────────────────────────────────────────
torch.save(G.state_dict(), "generator_cgan.pth")
torch.save(D.state_dict(), "discriminator_cgan.pth")
print("Saved generator_cgan.pth and discriminator_cgan.pth")


# ──────────────────────────────────────────────
# Generate final set of images  (10+ per class)
# ──────────────────────────────────────────────
def generate_images(generator, num_images=10, label=0, out_folder="generated"):
    os.makedirs(out_folder, exist_ok=True)
    generator.eval()
    with torch.no_grad():
        z      = torch.randn(num_images, LATENT_DIM, device=DEVICE)
        labels = torch.full((num_images,), label, dtype=torch.long, device=DEVICE)
        imgs   = generator(z, labels)          # (N, C, H, W) in [-1,1]
        imgs   = (imgs + 1) / 2               # rescale to [0,1]

    saved = []
    for i, img_tensor in enumerate(imgs):
        path = os.path.join(out_folder, f"img_{i+1:03d}.png")
        save_image(img_tensor, path)
        saved.append(path)

    return saved, imgs


print("\nGenerating 10 CLOSED eye images …")
closed_paths, closed_imgs = generate_images(G, num_images=10, label=0,
                                             out_folder=os.path.join(OUTPUT_DIR, "closed"))
print("Generating 10 OPEN eye images …")
open_paths, open_imgs = generate_images(G, num_images=10, label=1,
                                         out_folder=os.path.join(OUTPUT_DIR, "open"))


# ──────────────────────────────────────────────
# Visualise results in a nice grid
# ──────────────────────────────────────────────
def show_grid(imgs_tensor, title, cmap="gray"):
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for i, ax in enumerate(axes.flat):
        if i >= imgs_tensor.shape[0]:
            ax.axis("off")
            continue
        img_np = imgs_tensor[i].cpu().squeeze().numpy()
        ax.imshow(img_np, cmap=cmap if CHANNELS == 1 else None)
        ax.axis("off")
    plt.tight_layout()
    return fig


fig_closed = show_grid(closed_imgs, "Generated  –  Closed Eyes  (label = 0)")
fig_open   = show_grid(open_imgs,   "Generated  –  Open Eyes  (label = 1)")

fig_closed.savefig(os.path.join(OUTPUT_DIR, "grid_closed.png"), dpi=150)
fig_open.savefig(os.path.join(OUTPUT_DIR,   "grid_open.png"),   dpi=150)
print(f"\nSaved image grids to {OUTPUT_DIR}/")


# ──────────────────────────────────────────────
# Training loss curve
# ──────────────────────────────────────────────
plt.figure(figsize=(8, 4))
plt.plot(g_losses, label="Generator Loss",     color="steelblue")
plt.plot(d_losses, label="Discriminator Loss", color="tomato")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("cGAN Training Loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_loss.png"), dpi=150)
plt.show()
print("Done!")