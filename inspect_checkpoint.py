
import torch

path = "/home/rudranil/Desktop/Tumor/models/CNN_CE_best.pth.zip"

checkpoint = torch.load(
    path,
    map_location="cpu",
    weights_only=False
)

print("Checkpoint loaded successfully!")

print("\nAvailable keys:")
print(checkpoint.keys())

print("\nEpoch:", checkpoint["epoch"])
print("Loss type:", checkpoint["loss_type"])
print("Validation Dice:", checkpoint["val_dice"])

state = checkpoint["model_state_dict"]

print("\nNumber of parameter entries:", len(state))

print("\nModel parameter shapes:")

for name, tensor in state.items():
    print(name, tuple(tensor.shape))
