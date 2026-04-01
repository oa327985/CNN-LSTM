import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from model import CNN_LSTM_Drowsiness
from dataset import DrowsinessDataset

# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

dataset = DrowsinessDataset("dataset/")
loader = DataLoader(dataset, batch_size=8, shuffle=True)

model = CNN_LSTM_Drowsiness().to(device)
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)

for epoch in range(15):
    total_loss = 0
    batch_count = 0
    
    progress_bar = tqdm(loader, desc=f"Epoch {epoch+1:2d}/15", unit="batch")
    for videos, labels in progress_bar:
        videos = videos.to(device)
        labels = labels.to(device)

        outputs = model(videos)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        batch_count += 1
        
        # Update progress bar with current loss
        progress_bar.set_postfix({"loss": f"{loss.item():.6f}"})

    avg_loss = total_loss / batch_count
    print(f"✓ Epoch {epoch+1:2d}/15 completed | Avg Loss: {avg_loss:.6f}\n")

torch.save(model.state_dict(), "model.pth")
print("=" * 50)
print("✓ Training completed successfully!")
print("✓ Model saved to model.pth")
print("=" * 50)
