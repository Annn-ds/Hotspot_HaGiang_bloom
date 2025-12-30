"""
Model 1: U-Net Architecture cho Phân đoạn Điểm nóng Hoa nở
Sử dụng segmentation_models_pytorch để triển khai U-Net với encoder pretrained
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict
import segmentation_models_pytorch as smp


class DiceLoss(nn.Module):
    """
    Dice Loss cho segmentation tasks
    """
    
    def __init__(self, smooth: float = 1.0):
        """
        Args:
            smooth: Smoothing constant để tránh chia cho 0
        """
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            predictions: Predicted probabilities [B, 1, H, W]
            targets: Ground truth masks [B, 1, H, W]
            
        Returns:
            Dice loss value
        """
        # Flatten
        predictions = predictions.view(-1)
        targets = targets.view(-1)
        
        # Tính intersection và union
        intersection = (predictions * targets).sum()
        dice_score = (2. * intersection + self.smooth) / (
            predictions.sum() + targets.sum() + self.smooth
        )
        
        # Dice loss = 1 - Dice score
        return 1 - dice_score


class CombinedLoss(nn.Module):
    """
    Kết hợp BCE Loss và Dice Loss
    """
    
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        """
        Args:
            bce_weight: Trọng số cho BCE loss
            dice_weight: Trọng số cho Dice loss
        """
        super(CombinedLoss, self).__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_loss = DiceLoss()
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            logits: Raw model outputs (before sigmoid) [B, 1, H, W]
            targets: Ground truth masks [B, 1, H, W]
            
        Returns:
            Dictionary chứa total loss và các component losses
        """
        # BCE loss (nhận logits, không cần sigmoid)
        bce = self.bce_loss(logits, targets)
        
        # Dice loss (cần probabilities, áp dụng sigmoid)
        probs = torch.sigmoid(logits)
        dice = self.dice_loss(probs, targets)
        
        # Combined loss
        total_loss = self.bce_weight * bce + self.dice_weight * dice
        
        return {
            'loss': total_loss,
            'bce_loss': bce,
            'dice_loss': dice
        }


class UNetFlowerDetector(nn.Module):
    """
    U-Net model cho phát hiện điểm nóng hoa nở
    Sử dụng segmentation_models_pytorch với encoder pretrained
    """
    
    def __init__(
        self,
        in_channels: int = 7,
        classes: int = 1,
        encoder_name: str = "resnet34",
        encoder_weights: Optional[str] = "imagenet",
        activation: Optional[str] = None
    ):
        """
        Args:
            in_channels: Số kênh đầu vào (VD: 7 cho [R,G,B,NIR,NDVI,EVI,SAVI])
            classes: Số lớp output (1 cho binary segmentation)
            encoder_name: Tên encoder backbone
            encoder_weights: Pretrained weights ('imagenet' hoặc None)
            activation: Activation function ('sigmoid', None)
        """
        super(UNetFlowerDetector, self).__init__()
        
        # Xử lý in_channels khác 3 khi sử dụng ImageNet weights
        if encoder_weights == "imagenet" and in_channels != 3:
            # Tạo model với 3 channels trước
            self.model = smp.Unet(
                encoder_name=encoder_name,
                encoder_weights=encoder_weights,
                in_channels=3,
                classes=classes,
                activation=activation
            )
            
            # Thay thế conv đầu tiên để nhận in_channels
            # Lấy trọng số conv đầu tiên
            first_conv = self.model.encoder.conv1  # ResNet case
            
            # Tạo conv mới với in_channels
            new_conv = nn.Conv2d(
                in_channels,
                first_conv.out_channels,
                kernel_size=first_conv.kernel_size,
                stride=first_conv.stride,
                padding=first_conv.padding,
                bias=first_conv.bias is not None
            )
            
            # Khởi tạo trọng số
            # Với 3 kênh đầu tiên, copy weights từ ImageNet
            # Các kênh còn lại, khởi tạo ngẫu nhiên
            with torch.no_grad():
                # Copy 3 kênh đầu (RGB)
                new_conv.weight[:, :3, :, :] = first_conv.weight
                
                # Khởi tạo các kênh còn lại
                if in_channels > 3:
                    # Sử dụng trung bình của 3 kênh ImageNet
                    avg_weights = first_conv.weight.mean(dim=1, keepdim=True)
                    for i in range(3, in_channels):
                        new_conv.weight[:, i:i+1, :, :] = avg_weights
            
            # Thay thế conv đầu tiên
            self.model.encoder.conv1 = new_conv
        else:
            # Trường hợp bình thường
            self.model = smp.Unet(
                encoder_name=encoder_name,
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=classes,
                activation=activation
            )
        
        self.in_channels = in_channels
        self.classes = classes
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            Output tensor [B, classes, H, W]
        """
        return self.model(x)
    
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Prediction với threshold
        
        Args:
            x: Input tensor [B, C, H, W]
            threshold: Probability threshold
            
        Returns:
            Binary mask [B, 1, H, W]
        """
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.sigmoid(logits)
            predictions = (probs > threshold).float()
        
        return predictions


def build_model(config: Dict) -> nn.Module:
    """
    Build model từ config
    
    Args:
        config: Dictionary chứa model config
        
    Returns:
        PyTorch model
    """
    model_config = config.get('model', {})
    
    model = UNetFlowerDetector(
        in_channels=config['data']['in_channels'],
        classes=model_config.get('classes', 1),
        encoder_name=model_config.get('encoder_name', 'resnet34'),
        encoder_weights=model_config.get('encoder_weights', 'imagenet'),
        activation=model_config.get('activation', None)
    )
    
    return model


def get_loss_function(config: Dict) -> nn.Module:
    """
    Tạo loss function từ config
    
    Args:
        config: Dictionary chứa training config
        
    Returns:
        Loss function
    """
    training_config = config.get('training', {})
    loss_type = training_config.get('loss', 'combined')
    
    if loss_type == 'bce':
        return nn.BCEWithLogitsLoss()
    elif loss_type == 'dice':
        return DiceLoss()
    elif loss_type == 'combined':
        loss_weights = training_config.get('loss_weights', {})
        return CombinedLoss(
            bce_weight=loss_weights.get('bce', 0.5),
            dice_weight=loss_weights.get('dice', 0.5)
        )
    else:
        raise ValueError(f"Loss type không hỗ trợ: {loss_type}")


if __name__ == "__main__":
    # Test model
    print("Testing UNetFlowerDetector...")
    
    # Tạo model
    model = UNetFlowerDetector(
        in_channels=7,
        classes=1,
        encoder_name="resnet34",
        encoder_weights="imagenet"
    )
    
    # Test input
    batch_size = 2
    x = torch.randn(batch_size, 7, 256, 256)
    
    # Forward pass
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    # Test prediction
    pred = model.predict(x, threshold=0.5)
    print(f"Prediction shape: {pred.shape}")
    print(f"Unique values in prediction: {torch.unique(pred)}")
    
    # Test loss
    targets = torch.randint(0, 2, (batch_size, 1, 256, 256)).float()
    loss_fn = CombinedLoss()
    losses = loss_fn(output, targets)
    
    print(f"\nLoss values:")
    for name, value in losses.items():
        print(f"  {name}: {value.item():.4f}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
