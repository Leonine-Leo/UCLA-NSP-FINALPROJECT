import math
import numbers
import torch
from torch import nn
from torch.nn import functional as F


class LabelSmoothingCTCLoss(nn.Module):
    """
    #!CTC Loss with label smoothing for better generalization.
    
    Args:
        blank: Index of blank token (default: 0)
        smoothing: Smoothing parameter epsilon (default: 0.1)
        reduction: 'mean', 'sum', or 'none'
        zero_infinity: Whether to zero out infinite losses
    """
    def __init__(self, blank=0, smoothing=0.1, reduction='mean', zero_infinity=True):
        super().__init__()
        self.blank = blank
        self.smoothing = smoothing
        self.reduction = reduction
        self.zero_infinity = zero_infinity
        self.ctc_loss = nn.CTCLoss(blank=blank, reduction='none', zero_infinity=zero_infinity)

    def forward(self, log_probs, targets, input_lengths, target_lengths):
        """
        Compute label-smoothed CTC loss.
        
        Args:
            log_probs: Log probabilities (T, N, C) where T=time, N=batch, C=classes
            targets: Target sequences (N, S) where S=target sequence length
            input_lengths: Lengths of input sequences (N,)
            target_lengths: Lengths of target sequences (N,)
        """
        # Standard CTC loss
        loss = self.ctc_loss(log_probs, targets, input_lengths, target_lengths)

        # Add label smoothing by mixing with uniform distribution
        if self.smoothing > 0:
            # Compute entropy of the predictions as regularization
            # Higher entropy = more uniform = less confident
            probs = torch.exp(log_probs)
            entropy = -(probs * log_probs).sum(dim=-1).mean()

            # Mix CTC loss with entropy regularization
            # (1 - smoothing) weight on correct predictions
            # smoothing weight on encouraging uncertainty
            loss = (1 - self.smoothing) * loss - self.smoothing * entropy

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

print("✓ LabelSmoothingCTCLoss class defined")

class WhiteNoise(nn.Module):
    def __init__(self, std=0.1):
        super().__init__()
        self.std = std

    def forward(self, x):
        noise = torch.randn_like(x) * self.std
        return x + noise

class MeanDriftNoise(nn.Module):
    def __init__(self, std=0.1):
        super().__init__()
        self.std = std

    def forward(self, x):
        _, C = x.shape
        noise = torch.randn(1, C) * self.std
        return x + noise


class TimeMasking(nn.Module):
    """
    #! Time masking augmentation
    SpecAugment-style time masking for neural time series.
    Randomly masks out consecutive time steps.
    """
    def __init__(self, max_mask_length=20, n_masks=2, mask_value=0.0):
        super().__init__()
        self.max_mask_length = max_mask_length
        self.n_masks = n_masks
        self.mask_value = mask_value

    def forward(self, x):
        # x shape: (batch, time, channels)
        if not self.training: 
            return x
            
        batch_size, time_steps, channels = x.shape

        # Create a clone to avoid in-place modification errors
        x_masked = x.clone()

        for _ in range(self.n_masks):
            # Randomly choose mask length
            mask_length = torch.randint(1, self.max_mask_length + 1, (1,)).item()
            
            # Randomly choose start position
            # Ensure we don't go out of bounds

            max_start = max(1, time_steps - mask_length)
            mask_start = torch.randint(0, max_start, (1,)).item()
            
            # Apply mask
            x_masked[:, mask_start:mask_start + mask_length, :] = self.mask_value
            #print(f"Applied time mask from {mask_start} to {mask_start + mask_length}")

        return x_masked

print("✓ TimeMasking class defined")

#! FeatureMasking class defined
class FeatureMasking(nn.Module):
    def __init__(self, max_mask_features=20, n_masks=2, mask_value=0.0):
        super().__init__()
        self.max_mask_features = max_mask_features
        self.n_masks = n_masks
        self.mask_value = mask_value

    def forward(self, x):
        if not self.training: return x
        # x shape: (batch, time, channels)
        channels = x.shape[2]
        x_masked = x.clone()
        for _ in range(self.n_masks):
            mask_len = torch.randint(1, self.max_mask_features + 1, (1,)).item()
            start = torch.randint(0, channels - mask_len, (1,)).item()
            x_masked[:, :, start:start + mask_len] = self.mask_value
        return x_masked

class GaussianSmoothing(nn.Module):
    """
    Apply gaussian smoothing on a
    1d, 2d or 3d tensor. Filtering is performed seperately for each channel
    in the input using a depthwise convolution.
    Arguments:
        channels (int, sequence): Number of channels of the input tensors. Output will
            have this number of channels as well.
        kernel_size (int, sequence): Size of the gaussian kernel.
        sigma (float, sequence): Standard deviation of the gaussian kernel.
        dim (int, optional): The number of dimensions of the data.
            Default value is 2 (spatial).
    """

    def __init__(self, channels, kernel_size, sigma, dim=2):
        super(GaussianSmoothing, self).__init__()
        if isinstance(kernel_size, numbers.Number):
            kernel_size = [kernel_size] * dim
        if isinstance(sigma, numbers.Number):
            sigma = [sigma] * dim

        # The gaussian kernel is the product of the
        # gaussian function of each dimension.
        kernel = 1
        meshgrids = torch.meshgrid(
            [torch.arange(size, dtype=torch.float32) for size in kernel_size]
        )
        for size, std, mgrid in zip(kernel_size, sigma, meshgrids):
            mean = (size - 1) / 2
            kernel *= (
                1
                / (std * math.sqrt(2 * math.pi))
                * torch.exp(-(((mgrid - mean) / std) ** 2) / 2)
            )

        # Make sure sum of values in gaussian kernel equals 1.
        kernel = kernel / torch.sum(kernel)

        # Reshape to depthwise convolutional weight
        kernel = kernel.view(1, 1, *kernel.size())
        kernel = kernel.repeat(channels, *[1] * (kernel.dim() - 1))

        self.register_buffer("weight", kernel)
        self.groups = channels

        if dim == 1:
            self.conv = F.conv1d
        elif dim == 2:
            self.conv = F.conv2d
        elif dim == 3:
            self.conv = F.conv3d
        else:
            raise RuntimeError(
                "Only 1, 2 and 3 dimensions are supported. Received {}.".format(dim)
            )

    def forward(self, input):
        """
        Apply gaussian filter to input.
        Arguments:
            input (torch.Tensor): Input to apply gaussian filter on.
        Returns:
            filtered (torch.Tensor): Filtered output.
        """
        return self.conv(input, weight=self.weight, groups=self.groups, padding="same")
