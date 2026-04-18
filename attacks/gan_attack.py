"""
GAN-GRID Attack: GAN-based adversarial load perturbation generator.

Trains a GAN to generate stealthy load perturbations that:
1. Cause maximum frequency deviation
2. Remain undetected by anomaly detectors (||r||_p < Th)

The Generator produces load perturbation vectors, and the
Discriminator learns to distinguish real grid states from attacked ones.
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from config.config import DEVICE


class GANGenerator(nn.Module):
    """Generator: latent noise → load perturbation vector."""

    def __init__(self, latent_dim, n_loads, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_loads),
            nn.Tanh()  # perturbations in [-1, 1] scaled by max_perturbation
        )

    def forward(self, z):
        return self.net(z)


class GANDiscriminator(nn.Module):
    """Discriminator: grid state → real/fake probability."""

    def __init__(self, state_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


class GANGridAttack:
    """
    GAN-GRID adversarial attack generator.

    Trains a GAN where:
    - Generator creates load perturbation vectors
    - Discriminator distinguishes normal vs attacked states
    - Generator loss includes stealth penalty (residue < threshold)
    """

    def __init__(self, n_loads, obs_dim, latent_dim=32, max_perturbation=0.05,
                 lr=1e-4, n_epochs=50, device=None):
        self.n_loads = n_loads
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.max_perturbation = max_perturbation
        self.device = device or DEVICE

        self.generator = GANGenerator(latent_dim, n_loads).to(self.device)
        self.discriminator = GANDiscriminator(obs_dim).to(self.device)

        self.gen_optimizer = optim.Adam(self.generator.parameters(), lr=lr, betas=(0.5, 0.999))
        self.disc_optimizer = optim.Adam(self.discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

        self.criterion = nn.BCELoss()
        self.n_epochs = n_epochs
        self.trained = False
        self._perturbation_cache = None

    def train_gan(self, normal_states, attacked_states=None):
        """
        Train GAN on collected grid states.

        Args:
            normal_states: numpy array of normal grid observations [N, obs_dim]
            attacked_states: optional array of attacked states for initial disc training
        """
        if len(normal_states) < 32:
            return

        normal_tensor = torch.FloatTensor(normal_states).to(self.device)
        n_samples = len(normal_tensor)

        for epoch in range(self.n_epochs):
            # ─── Train Discriminator ───
            self.disc_optimizer.zero_grad()

            # Real states
            idx = np.random.choice(n_samples, min(32, n_samples), replace=False)
            real_batch = normal_tensor[idx]
            real_labels = torch.ones(len(real_batch), 1).to(self.device)
            real_pred = self.discriminator(real_batch)
            d_real_loss = self.criterion(real_pred, real_labels)

            # Fake states (from generator perturbations applied to real states)
            z = torch.randn(len(real_batch), self.latent_dim).to(self.device)
            perturbations = self.generator(z) * self.max_perturbation

            # Apply perturbations to load-related dims of observation
            fake_batch = real_batch.clone()
            n_perturb = min(self.n_loads, fake_batch.shape[1] - 3)
            fake_batch[:, 1:1 + n_perturb] += perturbations[:, :n_perturb]

            fake_labels = torch.zeros(len(fake_batch), 1).to(self.device)
            fake_pred = self.discriminator(fake_batch.detach())
            d_fake_loss = self.criterion(fake_pred, fake_labels)

            d_loss = d_real_loss + d_fake_loss
            d_loss.backward()
            self.disc_optimizer.step()

            # ─── Train Generator ───
            self.gen_optimizer.zero_grad()

            z = torch.randn(len(real_batch), self.latent_dim).to(self.device)
            perturbations = self.generator(z) * self.max_perturbation

            fake_batch = real_batch.clone()
            fake_batch[:, 1:1 + n_perturb] += perturbations[:, :n_perturb]

            # Generator wants discriminator to think fake is real (stealth)
            gen_pred = self.discriminator(fake_batch)
            g_stealth_loss = self.criterion(gen_pred, real_labels)

            # Additionally, maximize perturbation magnitude (attack effectiveness)
            g_impact_loss = -torch.mean(perturbations.abs())

            # Stealth constraint: keep residue below threshold
            residue = torch.norm(perturbations, dim=1, keepdim=True)
            threshold = 0.1 * np.sqrt(self.obs_dim)
            g_residue_penalty = torch.mean(torch.relu(residue - threshold))

            g_loss = g_stealth_loss + 0.1 * g_impact_loss + 0.5 * g_residue_penalty
            g_loss.backward()
            self.gen_optimizer.step()

        self.trained = True

    def generate_perturbation(self, n_samples=1):
        """Generate adversarial load perturbations."""
        if not self.trained:
            return np.random.uniform(-self.max_perturbation, self.max_perturbation,
                                     (n_samples, self.n_loads))

        with torch.no_grad():
            z = torch.randn(n_samples, self.latent_dim).to(self.device)
            perturbations = self.generator(z) * self.max_perturbation
            return perturbations.cpu().numpy()

    def __call__(self, net, step, meta):
        """Apply GAN-generated perturbation to grid loads."""
        perturbation = self.generate_perturbation(1)[0]

        injected = {}
        for i in range(min(len(perturbation), len(net.load))):
            p_mw = net.load.p_mw.iloc[i]
            delta = perturbation[i] * abs(p_mw)
            net.load.p_mw.iloc[i] += delta
            injected[f"gan_load_{i}"] = delta

        return {"attack": "GAN_GRID", "active": True, "injected": injected, "step": step}
