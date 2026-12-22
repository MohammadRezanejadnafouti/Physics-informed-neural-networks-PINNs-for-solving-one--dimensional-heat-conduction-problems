# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #

# -------------------------------------------------------------------- #
# PINN for 1D steady heat conduction                                   #
# with both Dirichlet and Neumann boundary conditions                  #
# See Fish and Belytschko (2007), p.99                                 #
# -------------------------------------------------------------------- #


import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Precision & device
torch.set_default_dtype(torch.float64)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Problem data
L = 4.0          # [m]
A = 0.1          # [m^2]
k = 2.0          # [W/(m·°C)]
s_line = 5.0     # [W/m]    (uniform line heat source)
q_bar = 5.0      # [W/m^2]  (prescribed heat flux at x=L)

Ak = A * k       # convenience

# Network
class NeuralNet(nn.Module):
    def __init__(self, WIDTH):
        super().__init__()
        self.fc1 = nn.Linear(1, WIDTH, bias=True)
        self.tanh1 = nn.Tanh()
        self.fc2 = nn.Linear(WIDTH, WIDTH, bias=True)
        self.tanh2 = nn.Tanh()
        self.fc3 = nn.Linear(WIDTH, 1, bias=True)

        # # Xavier init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        z = self.tanh1(self.fc1(x))
        z = self.tanh2(self.fc2(z))
        z = self.fc3(z)
        return z

# Collocation sampler
def sample_collocation(n):
    # Uniform in [0, L]
    return torch.rand(n, 1, device=device) * L

# Loss function
def total_loss(model, x_col, x_bc_left, x_bc_right):
    # PDE residual: r = d/dx(Ak dT/dx) + s_line
    x_col.requires_grad_(True)
    T = model(x_col)
     # Compute dT/dx
    dTdx = torch.autograd.grad(T, x_col, grad_outputs=torch.ones_like(T), create_graph=True)[0]
    # Compute Ak * dT/dx
    Ak_dTdx = Ak * dTdx
    # Compute d/dx [Ak * dT/dx]
    d_dx_Ak_dTdx = torch.autograd.grad(Ak_dTdx, x_col, grad_outputs=torch.ones_like(Ak_dTdx), create_graph=True)[0]
    # PDE: res = d/dx [Ak * dT/dx] + s
    r = d_dx_Ak_dTdx + s_line
    L_pde = torch.mean(r**2)

    # Left BC: T(0) = 0
    T_left = model(x_bc_left)
    L_bc_left = torch.mean(T_left**2)

    # Right BC (flux): -k * dT/dx(L) = q_bar
    x_bc_right.requires_grad_(True)
    T_right = model(x_bc_right) # The neural network predicts temperature at the right boundary x=L
    dTdx_right = torch.autograd.grad(T_right, x_bc_right, grad_outputs=torch.ones_like(T_right), create_graph=True)[0]
    flux_right = -k * dTdx_right
    L_bc_right = torch.mean((flux_right - q_bar)**2)

    return L_pde + L_bc_left + L_bc_right

# Hyperparameters
learning_rate = 1e-3
num_epochs_adam = 5000
num_collocation_points = 200
WIDTH = 256
# Collocation points (to evaluate L_PDE)
x_col = sample_collocation(num_collocation_points)
# Points (BC)
x_bc_left = torch.tensor([[0.0]], device=device)
x_bc_right = torch.tensor([[L]], device=device)

# Model & optimizers
model = NeuralNet(WIDTH).to(device)
optimizer_adam = torch.optim.Adam(model.parameters(), lr=learning_rate)

# Training with Adam (resample collocation each epoch)

for epoch in range(1, num_epochs_adam+1):
    optimizer_adam.zero_grad()
    loss = total_loss(model, x_col, x_bc_left, x_bc_right)
    loss.backward()
    optimizer_adam.step()
    if epoch % 200 == 0:
        print(f'Epoch {epoch:4d} | Loss: {loss.item():.3e}')


# Analytical solution for validation
def T_exact_np(x):
    return -12.5*x**2 + 97.5*x

def dTdx_exact_np(x):
    return -25.0*x + 97.5

def q_exact_np(x):
    # q(x) = -k * dT/dx (Fourier law, sign consistent with your BC)
    return -k * dTdx_exact_np(x)



# Plot Temperature predictions vs Analytical
x_plot = np.linspace(0.0, L, 300)[:,None]
x_plot_t = torch.tensor(x_plot, device=device)
with torch.no_grad():
    T_pred = model(x_plot_t).cpu().numpy().flatten()


# Plot Flux predictions vs Analytical
x_flux_t = torch.tensor(x_plot, device=device)
x_flux_t.requires_grad_(True)
T_flux = model(x_flux_t)
dTdx_flux = torch.autograd.grad(T_flux, x_flux_t, torch.ones_like(T_flux), create_graph=True)[0]
q_pred = (-k * dTdx_flux).detach().cpu().numpy().flatten()

# Exact flux on the grid
q_exact = q_exact_np(x_plot).flatten()

# Show flux boundary value at x=L for both
print(f"Flux at x=L (exact): q(L) = {q_exact_np(L):.6f} W/m^2")
print(f"Flux at x=L (PINN): q(L) = {q_pred[-1]:.6f} W/m^2")

plt.figure(figsize=(6,4))
plt.plot(x_plot, T_pred, 'r-', lw=2, label='PINN temperature $T(x)$')
plt.plot(x_plot, T_exact_np(x_plot), 'k--', lw=1.8, label='Analytical temperature$T^{\\mathrm{ex}}(x)$')
plt.xlabel('x [m]')
plt.ylabel('T(x) [°C]')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()



plt.figure(figsize=(6,4))
plt.plot(x_plot, q_pred, 'r-', lw=2, label='PINN flux $q(x)$')
plt.plot(x_plot, q_exact, 'k--', lw=1.8, label='Analytical flux $q^{\\mathrm{ex}}(x)$')
plt.xlabel('x [m]')
plt.ylabel('Heat flux $q(x)$ [W m$^{-2}$]')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

