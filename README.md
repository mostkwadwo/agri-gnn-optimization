# 🚜 Crop Rotation Optimization via Spatiotemporal GNNs & JAX

**A Prescriptive Analytics system that optimizes 5-year crop schedules using Graph Neural Networks and Hardware-Accelerated Simulation.**

![Status](https://img.shields.io/badge/Status-Complete-green)
![Tech](https://img.shields.io/badge/Stack-PyTorch_Geometric_|_JAX_|_Streamlit-blue)

## 📌 The Problem
Agricultural planning is complex. A farmer cannot simply plant the highest-yielding crop every year because:
1.  **Soil Depletion:** Corn drains Nitrogen; Soybeans restore it.
2.  **Pest Dynamics:** Pests migrate between adjacent fields (Spatial Dependency).
3.  **Search Space:** A 5-year plan has $4^5$ (1,024) possible combinations per field.

## 💡 The Solution
This system moves beyond *predictive* analytics (what will happen?) to *prescriptive* analytics (what should we do?).

### 1. Digital Twin Simulation
We model the farm as a **Graph Network**. 
*   **Nodes:** Fields.
*   **Edges:** Spatial proximity (pest spread vectors).
*   **Logic:** Simulated biological interactions (Nutrient runoff, pest contagion).

### 2. Graph Neural Network (GNN)
We train a **Spatial GCN (Graph Convolutional Network)** using `PyTorch Geometric` to learn the hidden dependencies between neighboring fields and yield outcomes.

### 3. JAX-Powered Optimization
We use **Google JAX** to perform vectorized Monte Carlo search.
*   **Capability:** Simulates 50,000 crop schedules in parallel.
*   **Result:** Finds the rotation sequence that maximizes yield while minimizing pest risk and soil degradation.

## 🛠️ Technical Stack
*   **Modeling:** PyTorch Geometric (GCN/GNN)
*   **Optimization:** JAX (Vectorized `vmap`, `jit` compilation)
*   **Visualization:** Streamlit, Plotly, NetworkX
*   **Data Pipeline:** Synthetic Data Generator with Graph Topology

## 🚀 How to Run

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt