import argparse
import os

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.utils import save_image
from torchvision import datasets

# Define Generator
class Generator(nn.Module):
    def __init__(self, latent_dim):
        super(Generator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(1024, 784),
            nn.Tanh()
        )

    def forward(self, z):
        img = self.model(z)
        img = img.view(img.size(0), 1, 28, 28)  # Reshape to (B, 1, 28, 28)
        return img

# Define Discriminator
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(784, 512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, img):
        img_flat = img.view(img.size(0), -1)  # Flatten image to (B, 784)
        validity = self.model(img_flat)
        return validity

# Training function
def train(dataloader, discriminator, generator, optimizer_G, optimizer_D, criterion):
    for epoch in range(args.n_epochs):
        for i, (imgs, _) in enumerate(dataloader):

            # Move data to GPU if available
            imgs = imgs.cuda()

            # Labels for real and fake images
            valid = torch.ones(imgs.size(0), 1, device=imgs.device)
            fake = torch.zeros(imgs.size(0), 1, device=imgs.device)

            # -----------------
            # Train Generator
            # -----------------
            optimizer_G.zero_grad()

            # Sample noise as generator input
            z = torch.randn(imgs.size(0), args.latent_dim, device=imgs.device)

            # Generate fake images
            gen_imgs = generator(z)

            # Calculate generator loss (fool discriminator)
            g_loss = criterion(discriminator(gen_imgs), valid)

            g_loss.backward()
            optimizer_G.step()

            # ---------------------
            # Train Discriminator
            # ---------------------
            optimizer_D.zero_grad()

            # Calculate discriminator loss for real and fake images
            real_loss = criterion(discriminator(imgs), valid)
            fake_loss = criterion(discriminator(gen_imgs.detach()), fake)

            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()

    
            print(f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(dataloader)}]"
                  f" [D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]")

            batches_done = epoch * len(dataloader) + i
            if batches_done % args.save_interval == 0:
                save_image(gen_imgs[:25],
                           f'images/{batches_done}.png',
                           nrow=5, normalize=True, value_range=(-1, 1))

# Main function
def main():
    os.makedirs('images', exist_ok=True)


    dataloader = torch.utils.data.DataLoader(
        datasets.MNIST('./data/mnist', train=True, download=True,
                       transform=transforms.Compose([
                           transforms.ToTensor(),
                           transforms.Normalize((0.5,), (0.5,))])),
        batch_size=args.batch_size, shuffle=True)

  
    generator = Generator(args.latent_dim).cuda()
    discriminator = Discriminator().cuda()

    optimizer_G = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))

    criterion = nn.BCELoss()

    train(dataloader, discriminator, generator, optimizer_G, optimizer_D, criterion)
    torch.save(generator.state_dict(), "mnist_generator.pt")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_epochs', type=int, default=200, help='number of epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='batch size')
    parser.add_argument('--lr', type=float, default=0.0002, help='learning rate')
    parser.add_argument('--latent_dim', type=int, default=100, help='dimensionality of the latent space')
    parser.add_argument('--save_interval', type=int, default=500, help='save every SAVE_INTERVAL iterations')
    args = parser.parse_args()

    main()