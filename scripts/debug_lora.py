import torch
from run_all_experiments import ViTModel, device

print('Creating ViTModel with LoRA...')
model = ViTModel(method='lora', adapter_dim=64, lora_rank=8)
model = model.to(device)
print('Trainable params count:', model.count_trainable_params())

# list first few parameter names and shapes
named = dict(model.named_parameters())
for i, (n, p) in enumerate(named.items()):
    if i < 20:
        print(f"param {i}: {n} shape={tuple(p.shape)} requires_grad={p.requires_grad}")

# Run a single forward/backward with random data
model.train()
input_tensor = torch.randn(2, 3, 224, 224).to(device)
out = model(input_tensor)
print('Output shape:', out.shape)
loss = out.mean()
loss.backward()

# Inspect gradients
tp = list(model.trainable_parameters())
for i, p in enumerate(tp[:20]):
    print(f"tp[{i}] grad is None?", p.grad is None, "norm=", None if p.grad is None else p.grad.detach().norm().item())

print('Done')
