import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
import matplotlib.pyplot as plt
import os

# 1. Load Data
def load_data():
    if not os.path.exists('data/processed/farm_data.pt'):
        raise FileNotFoundError("Run src/etl/generate_synthetic_data.py first!")
    
    data = torch.load('data/processed/farm_data.pt')
    x = data['x']  # Shape: (Num_Nodes, Features, Time_Steps)
    y = data['y']  # Shape: (Num_Nodes, Time_Steps)
    edge_index = data['edge_index']
    
    # Reshape for training: Treat every time step as a separate sample
    num_nodes, num_features, num_steps = x.shape
    
    # Train on first 80%, Test on last 20%
    split = int(num_steps * 0.8)
    
    return x, y, edge_index, split

# 2. Define the GNN
class FarmGNN(torch.nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.conv1 = GCNConv(num_features, 64)
        self.conv2 = GCNConv(64, 32)
        self.out = torch.nn.Linear(32, 1)

    def forward(self, x, edge_index):
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        h = F.dropout(h, p=0.2, training=self.training)
        h = self.conv2(h, edge_index)
        h = F.relu(h)
        out = self.out(h)
        return out.squeeze()

# 3. Training Loop
def train_model():
    x, y, edge_index, split_idx = load_data()
    num_features = x.shape[1]
    
    # Use CPU for compatibility (or 'mps' for Mac M1 if unstable, stick to 'cpu' for now)
    device = torch.device('cpu')
    print(f"🚀 Training on {device}")
    
    model = FarmGNN(num_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.MSELoss()
    
    losses = []
    
    print("Beginning Training...")
    
    for epoch in range(50):
        total_loss = 0
        model.train()
        
        # Loop through time steps
        for t in range(split_idx):
            x_t = x[:, :, t].to(device)
            y_t = y[:, t].to(device)
            
            optimizer.zero_grad()
            out = model(x_t, edge_index)
            loss = criterion(out, y_t)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / split_idx
        losses.append(avg_loss)
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch} | Training MSE Loss: {avg_loss:.4f}")

    # 4. Evaluation
    model.eval()
    test_loss = 0
    with torch.no_grad():
        for t in range(split_idx, x.shape[2]):
            x_t = x[:, :, t].to(device)
            y_t = y[:, t].to(device)
            out = model(x_t, edge_index)
            loss = criterion(out, y_t)
            test_loss += loss.item()
            
    avg_test_loss = test_loss / (x.shape[2] - split_idx)
    print(f"✅ Final Test MSE Loss: {avg_test_loss:.4f}")
    
    # Save Model
    if not os.path.exists('models'):
        os.makedirs('models')
    torch.save(model.state_dict(), 'models/gnn_yield_predictor.pth')
    print("💾 Model saved to models/gnn_yield_predictor.pth")
    
    plt.plot(losses)
    plt.savefig('models/training_curve.png')

if __name__ == "__main__":
    train_model()