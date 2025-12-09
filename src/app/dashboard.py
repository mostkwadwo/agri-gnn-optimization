import streamlit as st
import torch
import numpy as np
import pandas as pd
import plotly.express as px
import networkx as nx
import jax.numpy as jnp
from jax import random
import sys
import os

# Add project root to path so we can import our modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# Import our logic
# (We will redefine a simplified optimizer here for the dashboard to avoid import complexities)
from src.optimization.optimize_rotation import batch_evaluate, NUM_SAMPLES, NUM_YEARS

# Page Config
st.set_page_config(page_title="Agri-GNN Optimizer", layout="wide")

# --- 1. Load Data ---
@st.cache_data
def load_farm_data():
    if not os.path.exists('data/processed/farm_data.pt'):
        st.error("Data not found! Run src/etl/generate_synthetic_data.py first.")
        return None, None
    
    data = torch.load('data/processed/farm_data.pt')
    features = data['x'].numpy() # (Nodes, Features, Time)
    yields = data['y'].numpy()   # (Nodes, Time)
    
    # Create Grid Coordinates for Visualization (assuming 10x10 grid)
    num_nodes = features.shape[0]
    grid_size = int(np.sqrt(num_nodes))
    
    coords = []
    for i in range(num_nodes):
        x = i % grid_size
        y = i // grid_size
        coords.append({'Node': i, 'X': x, 'Y': y})
        
    return features, yields, pd.DataFrame(coords)

features, yields, coord_df = load_farm_data()

# --- SIDEBAR ---
st.sidebar.title("🚜 Farm Controls")
selected_node = st.sidebar.number_input("Select Field ID", 0, 99, 0)
year_view = st.sidebar.slider("Historical Year View", 0, 9, 9)

# --- MAIN LAYOUT ---
st.title("🌱 Crop Rotation Optimization System")
st.markdown("Powered by **Graph Neural Networks (GNN)** & **JAX Optimization**")

col1, col2 = st.columns([2, 1])

# --- MAP VIEW ---
with col1:
    st.subheader(f"Farm Yield Heatmap (Time Step: {year_view})")
    
    # Get yield for the selected time step
    current_yields = yields[:, year_view]
    coord_df['Yield'] = current_yields
    coord_df['Pest_Risk'] = features[:, 4, year_view] # Feature 4 is Pests
    
    # Plot Heatmap
    fig = px.density_heatmap(
        coord_df, x='X', y='Y', z='Yield', 
        nbinsx=10, nbinsy=10, 
        color_continuous_scale='Viridis',
        title="Yield Distribution (Darker = Higher Yield)"
    )
    fig.update_layout(width=600, height=500)
    
    # Highlight selected node
    sel_x = selected_node % 10
    sel_y = selected_node // 10
    fig.add_shape(type="rect",
        x0=sel_x-0.5, y0=sel_y-0.5, x1=sel_x+0.5, y1=sel_y+0.5,
        line=dict(color="Red", width=4),
    )
    
    st.plotly_chart(fig, use_container_width=True)

# --- FIELD DETAILS ---
with col2:
    st.subheader(f"Field #{selected_node} Analysis")
    
    # Get current state of the selected field
    # [N, P, K, Moisture, Pests]
    current_state = features[selected_node, :, -1] # Last known state
    
    # Radar Chart for Soil Health
    df_radar = pd.DataFrame(dict(
        r=[current_state[0], current_state[1], current_state[2], current_state[3], current_state[4]],
        theta=['Nitrogen', 'Phosphorus', 'Potassium', 'Moisture', 'Pest Risk']
    ))
    fig_radar = px.line_polar(df_radar, r='r', theta='theta', line_close=True, range_r=[0,1])
    st.plotly_chart(fig_radar, use_container_width=True)
    
    st.info(f"Current Pest Risk: {current_state[4]:.2f} (0=Safe, 1=Infested)")

# --- OPTIMIZATION SECTION ---
st.divider()
st.subheader("🤖 AI Prescription Engine")

if st.button(f"Optimize Rotation for Field {selected_node}"):
    with st.spinner("Running JAX simulations on 50,000 schedules..."):
        
        # Prepare Data for JAX
        # Convert numpy state to JAX array
        jax_soil = jnp.array(current_state)
        
        # Generate Schedules
        key = random.PRNGKey(42)
        random_schedules = random.randint(key, (NUM_SAMPLES, NUM_YEARS), 0, 4)
        
        # RUN JAX (Imported from optimization script)
        scores = batch_evaluate(random_schedules, jax_soil)
        best_idx = jnp.argmax(scores)
        best_schedule = random_schedules[best_idx]
        best_score = scores[best_idx]
        
        # Decode Output
        crop_map = {0: "Fallow (Rest)", 1: "Corn 🌽", 2: "Soybeans 🌱", 3: "Wheat 🌾"}
        human_schedule = [crop_map[int(c)] for c in best_schedule]
        
        st.success("Optimization Complete!")
        
        res_col1, res_col2 = st.columns(2)
        
        with res_col1:
            st.write("### 🏆 Optimal 5-Year Plan")
            for i, crop in enumerate(human_schedule):
                st.write(f"**Year {i+1}:** {crop}")
                
        with res_col2:
            st.write("### 📈 Projected Performance")
            st.metric("Predicted Total Yield Score", f"{best_score:.2f}")
            
            # Logic Explanation
            if current_state[0] < 0.3 and int(best_schedule[0]) != 1:
                st.write("💡 **AI Insight:** Soil Nitrogen was low (<0.3). The model correctly avoided planting Corn (a heavy feeder) in Year 1.")
            elif current_state[4] > 0.5 and int(best_schedule[0]) == 0:
                st.write("💡 **AI Insight:** High Pest Risk detected. The model recommended Fallow to break the pest cycle.")