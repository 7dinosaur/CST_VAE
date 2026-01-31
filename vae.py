import os
# 设置环境变量，允许重复加载OpenMP库（不安全但能快速运行）
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

# ---------------------- 1. 全局参数配置 ----------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 优先使用GPU
BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 1e-3
LATENT_DIM = 20  # 潜在变量z的维度
IMAGE_SIZE = 28 * 28  # MNIST图片是28x28，展平为一维向量

# 数据预处理：转为张量 + 归一化到[0,1]区间
transform = transforms.Compose([
    transforms.ToTensor(),
    # 注：VAE的输入如果是图片，通常归一化到[0,1]（因为解码器输出用Sigmoid映射到[0,1]）
])

# ---------------------- 2. 加载MNIST数据集 ----------------------
# 训练集
train_dataset = datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)
# 测试集（用于后续可视化，不参与训练）
test_dataset = datasets.MNIST(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

# 构建数据加载器
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ---------------------- 3. 定义VAE模型 ----------------------
class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_dims=[512, 256]):
        super(VAE, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # ---------------------- 编码器（Encoder）----------------------
        # 构建编码器线性层
        encoder_layers = []
        in_features = input_dim
        for h_dim in hidden_dims:
            encoder_layers.append(nn.Linear(in_features, h_dim))
            encoder_layers.append(nn.ReLU())
            in_features = h_dim
        self.encoder = nn.Sequential(*encoder_layers)

        # 编码器输出：均值（mu）和对数方差（log_var），维度均为latent_dim
        # 为什么用对数方差？避免方差为负数，同时优化更稳定
        self.mu_layer = nn.Linear(hidden_dims[-1], latent_dim)
        self.log_var_layer = nn.Linear(hidden_dims[-1], latent_dim)

        # ---------------------- 解码器（Decoder）----------------------
        # 构建解码器线性层（与编码器对称）
        decoder_layers = []
        in_features = latent_dim
        for h_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(in_features, h_dim))
            decoder_layers.append(nn.ReLU())
            in_features = h_dim
        # 最后一层用Sigmoid，将输出映射到[0,1]，与输入图片的像素范围一致
        decoder_layers.append(nn.Linear(in_features, input_dim))
        decoder_layers.append(nn.Sigmoid())
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x):
        """
        编码器：输入图片x，输出潜在变量z的均值mu和对数方差log_var
        """
        x = self.encoder(x)
        mu = self.mu_layer(x)
        log_var = self.log_var_layer(x)
        return mu, log_var

    def reparameterize(self, mu, log_var):
        """
        重参数化技巧：解决VAE中潜在变量z不可导的问题
        流程：先从标准正态分布中采样epsilon，再通过mu和log_var计算z = mu + sigma * epsilon
        """
        sigma = torch.exp(0.5 * log_var)  # 方差->标准差
        epsilon = torch.randn_like(sigma)  # 生成与sigma形状相同的标准正态分布采样
        z = mu + sigma * epsilon
        return z

    def decode(self, z):
        """
        解码器：输入潜在变量z，输出重构的图片
        """
        return self.decoder(z)

    def forward(self, x):
        """
        VAE前向传播完整流程：输入->编码->重参数化->解码->输出重构结果
        """
        # 展平输入图片（28x28->784）
        x = x.view(-1, self.input_dim)
        # 编码
        mu, log_var = self.encode(x)
        # 重参数化获取z
        z = self.reparameterize(mu, log_var)
        # 解码获取重构结果
        x_recon = self.decode(z)
        # 返回重构结果、mu、log_var（后两者用于计算损失函数）
        return x_recon, mu, log_var

# ---------------------- 4. 定义VAE损失函数 ----------------------
def vae_loss(x_recon, x, mu, log_var):
    """
    VAE的损失函数由两部分组成：
    1. 重构损失（Reconstruction Loss）：衡量重构图片与原始图片的差异，用二元交叉熵（BCE）
    2. KL散度损失（KL Divergence）：衡量潜在变量z的分布与标准正态分布的差异，约束z的分布
    """
    # 展平原始图片
    x = x.view(-1, IMAGE_SIZE)
    
    # 1. 重构损失：二元交叉熵（适用于像素值在[0,1]的图片）
    # reduction='sum' 按样本求和，后续可按需归一化
    recon_loss = nn.functional.binary_cross_entropy(x_recon, x, reduction='sum')
    
    # 2. KL散度损失：推导后的简化公式（针对正态分布）
    kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    
    # 总损失 = 重构损失 + KL散度损失
    total_loss = recon_loss + kl_loss
    return total_loss, recon_loss, kl_loss

# ---------------------- 5. 模型初始化与优化器配置 ----------------------
model = VAE(input_dim=IMAGE_SIZE, latent_dim=LATENT_DIM).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ---------------------- 6. 训练VAE模型 ----------------------
print("开始训练VAE...")
train_loss_history = []

for epoch in range(EPOCHS):
    model.train()  # 切换到训练模式
    total_epoch_loss = 0.0
    total_recon_loss = 0.0
    total_kl_loss = 0.0
    batch_count = 0

    for batch_idx, (data, _) in enumerate(train_loader):
        # 数据移至设备（GPU/CPU）
        data = data.to(DEVICE)
        
        # 梯度清零
        optimizer.zero_grad()
        
        # 前向传播
        x_recon, mu, log_var = model(data)
        
        # 计算损失
        total_loss, recon_loss, kl_loss = vae_loss(x_recon, data, mu, log_var)
        
        # 反向传播 + 优化
        total_loss.backward()
        optimizer.step()
        
        # 累计损失
        total_epoch_loss += total_loss.item()
        total_recon_loss += recon_loss.item()
        total_kl_loss += kl_loss.item()
        batch_count += 1

    # 计算本轮平均损失
    avg_epoch_loss = total_epoch_loss / (batch_count * BATCH_SIZE)
    avg_recon_loss = total_recon_loss / (batch_count * BATCH_SIZE)
    avg_kl_loss = total_kl_loss / (batch_count * BATCH_SIZE)
    
    # 保存损失历史
    train_loss_history.append(avg_epoch_loss)
    
    # 打印训练信息
    print(f"Epoch [{epoch+1}/{EPOCHS}], "
          f"Avg Total Loss: {avg_epoch_loss:.4f}, "
          f"Avg Recon Loss: {avg_recon_loss:.4f}, "
          f"Avg KL Loss: {avg_kl_loss:.4f}")

print("训练完成！")

# ---------------------- 7. 结果可视化 ----------------------
def visualize_results(model, test_loader, device, n_samples=16):
    """
    可视化：1. 原始图片 2. 重构图片 3. 从潜在空间采样生成的新图片
    """
    model.eval()  # 切换到评估模式（禁用Dropout等训练特有的层）
    with torch.no_grad():  # 禁用梯度计算，节省内存
        # 1. 获取测试集的一批数据，提取前n_samples张
        data, _ = next(iter(test_loader))
        data = data.to(device)
        x_recon, _, _ = model(data)
        
        # 整理原始图片和重构图片
        original_imgs = data.cpu().numpy()[:n_samples]
        recon_imgs = x_recon.view(-1, 1, 28, 28).cpu().numpy()[:n_samples]
        
        # 2. 从标准正态分布采样z，生成新图片
        z_sample = torch.randn(n_samples, LATENT_DIM).to(device)
        gen_imgs = model.decode(z_sample).view(-1, 1, 28, 28).cpu().numpy()
        
        # 3. 绘制图片
        fig, axes = plt.subplots(3, n_samples, figsize=(n_samples, 3))
        plt.axis('off')
        
        # 绘制原始图片
        for i, ax in enumerate(axes[0]):
            ax.imshow(original_imgs[i].squeeze(), cmap='gray')
            ax.axis('off')
        axes[0][0].set_ylabel('Original')
        
        # 绘制重构图片
        for i, ax in enumerate(axes[1]):
            ax.imshow(recon_imgs[i].squeeze(), cmap='gray')
            ax.axis('off')
        axes[1][0].set_ylabel('Reconstructed')
        
        # 绘制生成图片
        for i, ax in enumerate(axes[2]):
            ax.imshow(gen_imgs[i].squeeze(), cmap='gray')
            ax.axis('off')
        axes[2][0].set_ylabel('Generated')
        
        plt.tight_layout()
        plt.show()

# 调用可视化函数
visualize_results(model, test_loader, DEVICE)

# 绘制损失变化曲线
plt.figure(figsize=(10, 5))
plt.plot(train_loss_history, label='Total Train Loss')
plt.xlabel('Epoch')
plt.ylabel('Average Loss')
plt.title('VAE Training Loss Curve')
plt.legend()
plt.show()