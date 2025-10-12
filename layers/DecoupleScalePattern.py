import torch
import torch.nn as nn
import numpy as np


class DecoupleScalePattern(nn.Module):
    def __init__(self, seq_len: int, 
                 num_features: int, 
                 d_mark: int = 10,  # Solar数据集time2D=True时有10个时间特征
                 mlp_layers: int = 2, 
                 include_normalized: bool = True, 
                 include_timestamp: bool = True,
                 use_variate_embedding: bool = True,
                 ve_dim: int = 256,  # Variate Embedding维度
                 activation: str = 'gelu', 
                 eps: float = 1e-5):
        """
        Decouple Scale and Pattern normalization module.
        
        Args:
            seq_len: Input sequence length
            num_features: Number of channels/features
            d_mark: Timestamp feature dimension (8 for Solar with time2D=True)
            mlp_layers: Number of MLP layers (1, 2, or 3)
            include_normalized: Whether to include normalized x_enc in MLP input
            include_timestamp: Whether to include timestamp in MLP input
            use_variate_embedding: Whether to use variate embedding
            ve_dim: Variate embedding dimension
            activation: Activation function name (same as base model)
            eps: Small value for numerical stability
        """
        super(DecoupleScalePattern, self).__init__()
        self.seq_len = seq_len
        self.num_features = num_features
        self.d_mark = d_mark
        self.mlp_layers = mlp_layers
        self.include_normalized = include_normalized
        self.include_timestamp = include_timestamp
        self.use_variate_embedding = use_variate_embedding
        self.ve_dim = ve_dim
        self.eps = eps
        
        # Variate Embedding Layer - 为每个变量学习可区分的嵌入
        if self.use_variate_embedding:
            self.variate_embedding = nn.Embedding(num_features, ve_dim)
            # 使用 std = 1/sqrt(ve_dim) 初始化，保持合理的数值范围
            nn.init.normal_(self.variate_embedding.weight, mean=0, std=1.0/np.sqrt(ve_dim))
        
        # Calculate MLP input dimension
        input_dim = 2  # mean + std per channel
        if self.include_normalized:
            input_dim += seq_len  # normalized x_enc per channel
        if self.include_timestamp:
            input_dim += d_mark  # timestamp features (only first timestep)
        if self.use_variate_embedding:
            input_dim += ve_dim  # variate embedding per channel
            
        output_dim = 2  # predicted mean + std
        hidden_dim = 2 * (input_dim + output_dim)
        
        # Activation function mapping - 使用模块形式而不是函数形式
        activation_map = {
            'relu': nn.ReLU(),
            'gelu': nn.GELU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid()
        }
        
        if mlp_layers == 1:
            self.mlp = nn.Linear(input_dim, output_dim)
        elif mlp_layers == 2:
            act_fn = activation_map.get(activation.lower(), nn.GELU())
            self.mlp = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                act_fn,
                nn.Linear(hidden_dim, output_dim)
            )
        elif mlp_layers == 3:
            act_fn = activation_map.get(activation.lower(), nn.GELU())
            self.mlp = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                act_fn,
                nn.Linear(hidden_dim, hidden_dim),
                act_fn,
                nn.Linear(hidden_dim, output_dim)
            )
        elif mlp_layers == 4:
            act_fn = activation_map.get(activation.lower(), nn.GELU())
            self.mlp = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                act_fn,
                nn.Linear(hidden_dim, hidden_dim),
                act_fn,
                nn.Linear(hidden_dim, hidden_dim),
                act_fn,
                nn.Linear(hidden_dim, output_dim)
            )
        else:
            raise ValueError(f"Unsupported mlp_layers: {mlp_layers}. Only 1, 2, 3, 4 layers are supported.")
        
        # Store statistics for denormalization
        self.learned_mean = None
        self.learned_std = None
        
    def forward(self, x, x_mark=None, mode='norm'):
        """
        Args:
            x: Input tensor of shape (B, L, C) for norm, (B, H, C) for denorm
            x_mark: Timestamp features of shape (B, L, d_mark) for norm
            mode: 'norm' or 'denorm'
        """
        if mode == 'norm':
            return self._normalize(x, x_mark)
        elif mode == 'denorm':
            return self._denormalize(x)
        else:
            raise NotImplementedError(f"Mode {mode} not implemented")
    
    def _normalize(self, x, x_mark=None):
        """
        Normalize input and learn mean/std through MLP if enabled.
        
        Args:
            x: (B, L, C)
            x_mark: (B, L, d_mark)
        Returns:
            normalized x: (B, L, C)
        """
        B, L, C = x.shape
        
        # Calculate basic statistics per channel
        # dim2reduce = (1,) means reduce over sequence length dimension
        original_mean = torch.mean(x, dim=1, keepdim=True)  # (B, 1, C)
        original_std = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps)  # (B, 1, C)
        
        # Normalize input
        x_normalized = (x - original_mean) / original_std  # (B, L, C)
        
        # Prepare MLP input: (B, C, input_dim)
        mlp_inputs = []
        
        # Add mean and std: (B, 1, C) -> (B, C, 1) each
        mlp_inputs.append(original_mean.permute(0, 2, 1))  # (B, C, 1)
        mlp_inputs.append(original_std.permute(0, 2, 1))   # (B, C, 1)
        
        if self.include_normalized:
            # Add normalized x_enc: (B, L, C) -> (B, C, L)
            mlp_inputs.append(x_normalized.permute(0, 2, 1))  # (B, C, L)
        
        if self.include_timestamp and x_mark is not None:
            # Add timestamp (only first timestep, shared across channels): (B, d_mark) -> (B, C, d_mark)
            timestamp_first = x_mark[:, 0, :]  # (B, d_mark) - only first timestep
            timestamp_expanded = timestamp_first.unsqueeze(1).expand(B, C, -1)  # (B, C, d_mark)
            mlp_inputs.append(timestamp_expanded)
        
        if self.use_variate_embedding:
            # Add variate embedding: (C, ve_dim) -> (B, C, ve_dim)
            variate_indices = torch.arange(C, device=x.device)  # (C,)
            variate_emb = self.variate_embedding(variate_indices)  # (C, ve_dim)
            variate_emb_expanded = variate_emb.unsqueeze(0).expand(B, -1, -1)  # (B, C, ve_dim)
            mlp_inputs.append(variate_emb_expanded)
        
        # Concatenate all features: (B, C, input_dim)
        mlp_input = torch.cat(mlp_inputs, dim=2)  # (B, C, input_dim)
        
        # Pass through MLP: (B, C, input_dim) -> (B, C, 2)
        mlp_output = self.mlp(mlp_input)  # (B, C, 2)
        
        # Extract learned mean and std: (B, C, 1) -> (B, 1, C)
        self.learned_mean = mlp_output[:, :, 0:1].permute(0, 2, 1)  # (B, 1, C)
        self.learned_std = mlp_output[:, :, 1:2].permute(0, 2, 1)   # (B, 1, C)
            
        return x_normalized
    
    def _denormalize(self, x):
        """
        Denormalize output using learned mean/std.
        
        Args:
            x: (B, H, C) - model output
        Returns:
            denormalized x: (B, H, C)
        """
        if self.learned_mean is None or self.learned_std is None:
            raise RuntimeError("Must call normalize first to learn mean/std")
        
        # Remove current mean and std from model output
        current_mean = torch.mean(x, dim=1, keepdim=True)  # (B, 1, C)
        current_std = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps)  # (B, 1, C)
        
        x_normalized = (x - current_mean) / current_std
        
        # Apply learned mean and std
        x_denormalized = x_normalized * self.learned_std + self.learned_mean
        
        return x_denormalized
