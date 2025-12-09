import numpy as np
import pandas as pd
import networkx as nx
import torch
from torch_geometric.utils import from_networkx
import os

# Configuration
NUM_FIELDS = 100  # Number of nodes
YEARS = 5
SEASONS_PER_YEAR = 2  # e.g., Spring/Fall
TOTAL_STEPS = YEARS * SEASONS_PER_YEAR
GRID_SIZE = int(np.sqrt(NUM_FIELDS))

def generate_farm_graph():
    """
    Creates a grid-like farm graph.
    Nodes are fields. Edges connect immediate neighbors.
    """
    # Create a grid graph (fields connected by physical borders)
    G = nx.grid_2d_graph(GRID_SIZE, GRID_SIZE)
    
    # Relabel nodes to integers 0 to N-1
    G = nx.convert_node_labels_to_integers(G)
    
    return G

def simulate_features(G, num_steps):
    """
    Simulates features for every node over time.
    Features: [Nitrogen, Phosphorus, Potassium, Soil_Moisture, Pest_Pressure]
    """
    num_nodes = G.number_of_nodes()
    
    # 5 features per node per timestep
    # Shape: (Num_Nodes, Num_Features, Time_Steps)
    features = np.zeros((num_nodes, 5, num_steps))
    
    # Target: Yield (scalar per node per timestep)
    yields = np.zeros((num_nodes, num_steps))
    
    # Initialize random starting states for all fields
    # N, P, K between 0.0 and 1.0
    current_state = np.random.rand(num_nodes, 5) 
    
    for t in range(num_steps):
        # 1. Natural fluctuation (weather effects)
        weather_rain = np.random.normal(0, 0.1) # Global rain effect
        
        for n in range(num_nodes):
            # Update Soil Moisture based on rain
            current_state[n, 3] = np.clip(current_state[n, 3] + weather_rain, 0, 1)
            
            # Pest Spread Logic (Graph Dependency!)
            # If neighbors have high pests (idx 4), I get pests
            neighbor_pests = [current_state[nbr, 4] for nbr in G.neighbors(n)]
            if neighbor_pests:
                avg_neighbor_pest = np.mean(neighbor_pests)
                if avg_neighbor_pest > 0.6:
                    current_state[n, 4] += 0.2 # Contagion
            
            # Decay pests naturally if no contagion
            current_state[n, 4] = max(0, current_state[n, 4] - 0.1)
            
            # Randomize usage (simulating nutrient depletion from crops)
            usage = np.random.rand(3) * 0.1
            current_state[n, 0:3] -= usage # Deplete N, P, K
            current_state[n, 0:3] += np.random.rand(3) * 0.15 # Fertilize
            
            # Clip values to 0-1
            current_state[n] = np.clip(current_state[n], 0, 1)
            
        # Store state
        features[:, :, t] = current_state
        
        # Calculate Yield based on "Agricultural Science" formula
        # Yield = (N+P+K) * Moisture - (Pest * 2)
        # This is the function our GNN needs to learn!
        nutrient_score = np.mean(current_state[:, 0:3], axis=1)
        moisture_score = current_state[:, 3]
        pest_penalty = current_state[:, 4] * 2.0
        
        step_yield = (nutrient_score * 0.5) + (moisture_score * 0.5) - pest_penalty
        yields[:, t] = step_yield

    return features, yields

def save_data():
    print("🚜 Generating Virtual Farm...")
    G = generate_farm_graph()
    features, yields = simulate_features(G, TOTAL_STEPS)
    
    # Convert to PyTorch Geometric Data
    # Edge Index
    adj = nx.to_scipy_sparse_array(G).tocoo()
    row = torch.from_numpy(adj.row.astype(np.int64)).to(torch.long)
    col = torch.from_numpy(adj.col.astype(np.int64)).to(torch.long)
    edge_index = torch.stack([row, col], dim=0)
    
    # Features and Targets
    x = torch.from_numpy(features).float() # (N, Features, Time)
    y = torch.from_numpy(yields).float()   # (N, Time)
    
    print(f"✅ Generated Graph with {G.number_of_nodes()} fields and {G.number_of_edges()} connections.")
    print(f"✅ Feature Shape: {x.shape} | Target Shape: {y.shape}")
    
    # Save
    torch.save({'x': x, 'y': y, 'edge_index': edge_index}, 'data/processed/farm_data.pt')
    print("💾 Saved to data/processed/farm_data.pt")

if __name__ == "__main__":
    save_data()