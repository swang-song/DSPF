import torch
import torch.nn as nn
import numpy as np


def extract_windows(data, L, H, S=4):
    """Extract look-back and future windows from time series data with a step size of 4.
    Args:
        data: np.array of shape (T,), time series for one channel.
        L: Look-back window length.
        H: Forecast horizon.
        S: Incremental step.
    Returns:
        X: np.array of shape (N, L), look-back windows.
        Y: np.array of shape (N, H), future windows.
    """
    T = len(data)
    N = T - L - H + 1
    X = np.array([data[i:i+L] for i in range(0, N, S)])
    Y = np.array([data[i+L:i+L+H] for i in range(0, N, S)])
    return X, Y


def compute_transformations(train_data, L, H, tau=0.9, method='fraction_of_max'):
    """Precompute padded U and V transformations for each channel with mean shifting.
    Args:
        train_data: np.array of shape (T, C), training time series data.
        L: Look-back window length.
        H: Forecast horizon.
        tau: Threshold factor for singular values.
        method: 'paper', 'fraction_of_max', 'larger_than_meanshift', or 'cumulative_sum'.
    Returns:
        A dictionary containing:
            'U_padded': np.array of shape (C, L, m_max), padded U matrices.
            'V_padded': np.array of shape (C, H, m_max), padded V matrices.
            'm_max': int, maximum number of components across channels.
            'S_stack': np.array of shape (C, min(L,H)), stacked singular values.
            'mean_shift_singular_values': np.array of shape (C,), mean shift singular values.
            'X_means': np.array of shape (C, L), means of look-back windows for each channel.
            'Y_means': np.array of shape (C, H), means of future windows for each channel.
    """
    T, C = train_data.shape
    U_list, V_list = [], []
    m_list = []
    S_list = []
    mean_shift_singular_values = []
    X_means_list = []
    Y_means_list = []
    
    for c in range(C):
        # Extract windows
        X_c, Y_c = extract_windows(train_data[:, c], L, H)
        
        # Compute means for centering and store them
        X_c_mean = np.mean(X_c, axis=0)  # Shape (L,)
        Y_c_mean = np.mean(Y_c, axis=0)  # Shape (H,)
        X_means_list.append(X_c_mean)
        Y_means_list.append(Y_c_mean)
        
        # Center the data by subtracting the mean
        X_c_centered = X_c - X_c_mean
        Y_c_centered = Y_c - Y_c_mean
        
        # Compute covariance matrix on centered data
        cov = X_c_centered.T @ Y_c_centered  # (L, H)
        U, S, V = np.linalg.svd(cov, full_matrices=False)
        S = S / T
        
        # Compute a singular value-like metric for the mean shift
        mean_vector_X = np.ones(L) / np.sqrt(L)
        mean_vector_Y = np.ones(H) / np.sqrt(H)
        mean_shift_singular_value = np.abs(np.dot(mean_vector_X.T, cov) @ mean_vector_Y) / T
        mean_shift_singular_values.append(mean_shift_singular_value)
        
        # Select threshold based on the specified method
        if method == 'paper':
            threshold = tau * max(L, H)
            mask = S > threshold
        elif method == 'fraction_of_max':
            threshold = tau * S[0]
            mask = S > threshold
        elif method == 'larger_than_meanshift':
            threshold = mean_shift_singular_value
            mask = S > threshold
        else:
            total_sum = np.sum(S)
            cumulative_sum = np.cumsum(S)
            mask = cumulative_sum <= tau * total_sum
            if np.sum(mask) == 0:  # Ensure at least one component is selected
                mask[0] = True

            # Extend the mask to include similar singular values
            m = np.where(mask)[0][-1]  # Index of the last True in the initial mask
            S_m = S[m]  # Value of the last included singular value
            similarity_threshold = 0.99  # Threshold for similarity (adjustable)
            additional = np.where(S[m+1:] >= similarity_threshold * S_m)[0]  # Indices of similar values
            if len(additional) > 0:
                n = m + 1 + additional[-1]  # Last index to include
                mask[m+1:n+1] = True
        
        U_selected = U[:, mask]  # (L, m_c)
        V_selected = V[mask, :].T  # (H, m_c)
        U_list.append(U_selected)
        V_list.append(V_selected)
        m_list.append(mask.sum())
        S_list.append(S)
    
    m_max = max(m_list)
    print(f"m_max: {m_max} at index={m_list.index(m_max)}, m_min={min(m_list)}")
    U_padded_list = []
    V_padded_list = []
    for U_c, V_c, m_c in zip(U_list, V_list, m_list):
        U_padded = np.pad(U_c, ((0, 0), (0, m_max - m_c)), 'constant')
        V_padded = np.pad(V_c, ((0, 0), (0, m_max - m_c)), 'constant')
        U_padded_list.append(U_padded)
        V_padded_list.append(V_padded)
    
    U_padded = np.stack(U_padded_list, axis=0)  # (C, L, m_max)
    V_padded = np.stack(V_padded_list, axis=0)  # (C, H, m_max)
    S_stack = np.stack(S_list, axis=0)  # (C, min(L,H))
    mean_shift_singular_values = np.array(mean_shift_singular_values)
    X_means = np.stack(X_means_list, axis=0)  # (C, L)
    Y_means = np.stack(Y_means_list, axis=0)  # (C, H)
    
    # Return all outputs in a dictionary
    return {
        'U_padded': U_padded,
        'V_padded': V_padded,
        'm_max': m_max,
        'S_stack': S_stack,
        'mean_shift_singular_values': mean_shift_singular_values,
        'X_means': X_means,
        'Y_means': Y_means
    }


class SIN(nn.Module):
    def __init__(self, L, H, C):
        """Initialize SIN module with padded transformations.
        Args:
            L: Look-back window length.
            H: Forecast horizon.
            C: Channel number.
        """
        super().__init__()
        self.phi = nn.Parameter(torch.ones(C, min(L,H)))
        self.scale = (H / L) ** 0.5
        self.L = L
        self.H = H
        self.C = C
        
        # Pre-register buffers with correct shapes but zero values
        # The actual m_max will be determined during SVD_Init, but we assume max possible size
        # max_rank = min(L, H)  # Maximum possible rank
        max_rank=1
        
        self.register_buffer('U', torch.zeros(C, L, max_rank))
        self.register_buffer('V', torch.zeros(C, H, max_rank))  
        self.register_buffer('m_max', torch.tensor(max_rank, dtype=torch.int32))
        self.register_buffer('X_means', torch.zeros(C, L))
        self.register_buffer('Y_means', torch.zeros(C, H))

    def SVD_Init(self, SINorm_Stats, device=None):
        if device is None:
            device = next(self.parameters()).device
        
        # Get actual dimensions from statistics
        m_max_actual = SINorm_Stats['m_max']
        
        # Update buffers with actual values, keeping the pre-allocated size
        self.U[:, :, :m_max_actual] = torch.tensor(SINorm_Stats['U_padded'], dtype=torch.float32, device=device)
        self.V[:, :, :m_max_actual] = torch.tensor(SINorm_Stats['V_padded'], dtype=torch.float32, device=device)
        self.m_max = torch.tensor(m_max_actual, dtype=torch.int32, device=device)
        self.X_means = torch.tensor(SINorm_Stats['X_means'], dtype=torch.float32, device=device)
        self.Y_means = torch.tensor(SINorm_Stats['Y_means'], dtype=torch.float32, device=device)
        
        print(f"self.m_max = {self.m_max}")

    def forward(self, x, mode='normalize', theta_x=None):
        """Forward pass for normalization or denormalization.
        Args:
            x: Tensor of shape (B, L, C) for normalize, (B, H, C) for denormalize.
            mode: 'normalize' or 'denormalize'.
            theta_x: Tensor of shape (B, C, m_max) from normalization (for denormalize).
        Returns:
            Normalized or denormalized tensor, and theta_x (if normalize).
        """
        if mode == 'normalize':
            x = x - self.X_means.T
            theta_x = torch.einsum('blc,clm->bcm', x, self.U)  # (B, C, m_max)
            x1 = torch.einsum('bcm,clm->blc', theta_x, self.U)  # (B, L, C)
            x = x - x1  # (B, L, C)
            return x, theta_x
        
        elif mode == 'denormalize':
            theta_y = self.phi[None, :, :self.m_max] * theta_x  # (B, C, m_max)
            y = self.scale * torch.einsum('bcm,chm->bhc', theta_y, self.V)  # (B, H, C)
            y = x + y  # (B, H, C)
            y = y + self.Y_means.T
            return y
