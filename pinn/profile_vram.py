import torch
from model import ParticleDynamicsNet

def profile_memory():
    if not torch.cuda.is_available():
        print("CUDA not available")
        return

    device = torch.device("cuda:0")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    # User's target config
    N = 64000
    K = 64
    H = 1024
    R = 6
    
    # Model footprint
    model = ParticleDynamicsNet(hidden_dim=H, neighbor_count=K).to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler(device="cuda", enabled=True)
    
    # Fake inputs
    pos = torch.rand(N, 3, device=device)
    vel = torch.rand(N, 3, device=device)
    phase = torch.randint(0, 2, (N, 1)).float().to(device)
    stats = {
        "pos_mean": torch.zeros(3, device=device),
        "pos_std": torch.ones(3, device=device),
        "vel_mean": torch.zeros(3, device=device),
        "vel_std": torch.ones(3, device=device),
    }
    neighbor_indices = torch.randint(0, N, (N, K), device=device)
    
    mem_model = torch.cuda.max_memory_allocated(device) / 1024**2
    print(f"Model parameters: {mem_model:.2f} MB")
    
    torch.cuda.reset_peak_memory_stats()
    
    # Forward pass (1 step) with AMP
    with torch.amp.autocast(device_type="cuda", enabled=True):
        delta_v = model(pos, vel, stats, neighbor_indices=neighbor_indices, phase=phase)
        loss = delta_v.pow(2).mean()

    mem_fwd = torch.cuda.max_memory_allocated(device) / 1024**2
    print(f"After 1 step forward peak memory (including model): {mem_fwd:.2f} MB")
    
    # Backward pass
    scaler.scale(loss).backward()
    mem_bwd = torch.cuda.max_memory_allocated(device) / 1024**2
    print(f"After 1 step backward peak memory: {mem_bwd:.2f} MB")
    
    # Optimizer step
    scaler.step(optimizer)
    mem_opt = torch.cuda.max_memory_allocated(device) / 1024**2
    print(f"After optimizer step peak memory: {mem_opt:.2f} MB")
    
    # Rollout simulator
    # In train.py, they unroll multiple steps. Let's unroll 4 steps.
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad()
    
    loss_acc = 0.0
    for k in range(R):
        with torch.amp.autocast(device_type="cuda", enabled=True):
            delta_v = model(pos, vel, stats, neighbor_indices=neighbor_indices, phase=phase)
            # pseudo physics step
            pos = pos + vel * 0.004 + delta_v
            vel = vel + delta_v / 0.004
            loss_acc = loss_acc + delta_v.pow(2).mean()
            
    scaler.scale(loss_acc).backward()
    mem_rollout = torch.cuda.max_memory_allocated(device) / 1024**2
    print(f"Peak memory for {R}-step rollout training: {mem_rollout:.2f} MB")
    
if __name__ == '__main__':
    profile_memory()
