import torch
from torch import nn
import torch.nn.functional as F

from .augmentations import GaussianSmoothing


class GRUDecoder(nn.Module):
    def __init__(
        self,
        neural_dim,
        n_classes,
        hidden_dim,
        layer_dim,
        nDays=24,
        dropout=0,
        device="cuda",
        strideLen=4,
        kernelLen=14,
        gaussianSmoothWidth=0,
        bidirectional=False,
        normalization=True,
    ):
        super(GRUDecoder, self).__init__()

        self.layer_dim = layer_dim
        self.hidden_dim = hidden_dim
        self.neural_dim = neural_dim
        self.n_classes = n_classes
        self.nDays = nDays
        self.device = device
        self.dropout = dropout
        self.strideLen = strideLen
        self.kernelLen = kernelLen
        self.gaussianSmoothWidth = gaussianSmoothWidth
        self.bidirectional = bidirectional
        self.normalization = normalization

        # 1. Gaussian Smoothing
        self.gaussianSmoother = GaussianSmoothing(
            neural_dim, 20, self.gaussianSmoothWidth, dim=1
        )
        
        # 2. Day-specific Bias
        self.dayBias = torch.nn.Parameter(torch.zeros(nDays, 1, neural_dim))

        # =================================================================
        # Method 8: 1D-CNN Feature Extractor
        # =================================================================
        
        cnn_out_channels = hidden_dim 
        
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(
                in_channels=neural_dim, 
                out_channels=cnn_out_channels,
                kernel_size=kernelLen, 
                stride=strideLen,
                padding=0 
            ),
            nn.SiLU(), 
            nn.Dropout(p=dropout),
        )
        
        # =================================================================

        # 3. GRU Layers
        self.gru_decoder = nn.GRU(
            input_size=cnn_out_channels,
            hidden_size=hidden_dim,   
            num_layers=layer_dim,
            batch_first=True,
            dropout=self.dropout,
            bidirectional=self.bidirectional,
        )
        
        # GRU 
        for name, param in self.gru_decoder.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(param)
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)

        # 4. Output Head (MLP)
        if self.normalization:
            norm_dim = hidden_dim * 2 if self.bidirectional else hidden_dim
            self.layer_norm = nn.LayerNorm(norm_dim)
        
        rnn_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        projection_dim = hidden_dim 

        self.fc_decoder_out = nn.Sequential(
            nn.Linear(rnn_output_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(projection_dim, n_classes + 1)
        )

    def forward(self, neuralInput, dayIdx):
        # 1. Preprocessing
        neuralInput = torch.permute(neuralInput, (0, 2, 1))
        neuralInput = self.gaussianSmoother(neuralInput)
        
        # 2. Apply Day Bias
        neuralInput = torch.permute(neuralInput, (0, 2, 1))
        neuralInput = neuralInput + torch.index_select(self.dayBias, 0, dayIdx)

        # =================================================================
        # Method 8: CNN Forward Pass
        # =================================================================
        # CNN requires input: [Batch, In_Channels, Time]
        x = torch.permute(neuralInput, (0, 2, 1))
        
        # Apply CNN
        x = self.feature_extractor(x)
        
        # Prepare for GRU: [Batch, New_Time, Out_Channels]
        x = torch.permute(x, (0, 2, 1))
        # =================================================================

        # 3. RNN Forward Pass
        if self.bidirectional:
            h0 = torch.zeros(
                self.layer_dim * 2,
                x.size(0),
                self.hidden_dim,
                device=self.device,
            ).requires_grad_()
        else:
            h0 = torch.zeros(
                self.layer_dim,
                x.size(0),
                self.hidden_dim,
                device=self.device,
            ).requires_grad_()

        hid, _ = self.gru_decoder(x, h0.detach())
        
        # 4. Output
        if self.normalization:
            hid = self.layer_norm(hid)
        
        seq_out = self.fc_decoder_out(hid)
        
        return seq_out
