import math
import torch
import torch.nn as nn
from einops import repeat

class S4D(nn.Module):
    def __init__(self, d_model, d_state=64, dropout=0.0):
        super().__init__()
        self.h = d_model
        self.n = d_state

        self.D = nn.Parameter(torch.randn(self.h))

        C = torch.randn(self.h, self.n // 2, dtype=torch.cfloat)
        self.C = nn.Parameter(torch.view_as_real(C))

        log_A_real = torch.log(0.5 * torch.ones(self.h, self.n // 2))
        A_imag = math.pi * repeat(torch.arange(self.n // 2), 'n -> h n', h=self.h)
        self.log_A_real = nn.Parameter(log_A_real)
        self.A_imag = nn.Parameter(A_imag)

        self.log_dt = nn.Parameter(torch.rand(self.h) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))

        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.output_linear = nn.Sequential(
            nn.Linear(self.h, 2 * self.h),
            nn.GLU(dim=-1),
        )

    def forward(self, u, dt):
        B, L, H = u.shape

        A = -torch.exp(self.log_A_real) + 1j * self.A_imag
        C = torch.view_as_complex(self.C)
        dt_base = torch.exp(self.log_dt)

        dt_actual = dt * dt_base.unsqueeze(0).unsqueeze(0)
        inv_A = 1.0 / A

        x = torch.zeros((B, H, self.n // 2), dtype=torch.cfloat, device=u.device)
        outputs = []

        for t in range(L):
            u_t = u[:, t, :].unsqueeze(-1)
            dt_t = dt_actual[:, t, :].unsqueeze(-1)
            
            A_bar = torch.exp(dt_t * A)
            B_bar = (A_bar - 1.0) * inv_A
            
            x = A_bar * x + B_bar * u_t
            
            y_t = 2 * torch.einsum('hn, bhn -> bh', C, x).real
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)
        y = y + u * self.D.unsqueeze(0).unsqueeze(0)

        y = self.dropout(self.activation(y))
        y = self.output_linear(y)

        return y