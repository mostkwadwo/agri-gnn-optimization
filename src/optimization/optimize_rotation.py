import jax
import jax.numpy as jnp
import numpy as np
import time

# --- CONFIGURATION ---
# Crop Types: 0=Fallow, 1=Corn, 2=Soybeans, 3=Wheat
# Soil Features: [Nitrogen, Phosphorus, Potassium, Moisture, Pests]
NUM_YEARS = 5
NUM_SAMPLES = 50000  # We will test 50,000 schedules instantly

# --- AGRONOMIC LOGIC (The "Environment" in JAX) ---
# In a real app, this would be a distilled version of your GNN.
# Here, we hard-code the biological rules to simulate the field's response.

@jax.jit
def step_field(carry, crop_type):
    """
    Simulates one season of farming.
    carry: (current_soil_state, current_total_yield)
    crop_type: integer (0,1,2,3)
    """
    soil, total_yield = carry
    
    # 1. Define Crop Impacts (Static Lookup Tables logic via `jax.lax.switch` or math)
    # Simplified Logic:
    # Corn (1): High Yield, Drains Nitrogen (-0.3), Increases Pests
    # Soy (2): Medium Yield, Adds Nitrogen (+0.2), Neutral Pests
    # Wheat (3): Low Yield, Low Drain (-0.1)
    # Fallow (0): 0 Yield, Recovers Soil (+0.1), Kills Pests
    
    # Extract Nitrogen (index 0) and Pests (index 4)
    nitrogen = soil[0]
    pests = soil[4]
    
    # Calculate Yield for this step
    # Base yields: Fallow=0, Corn=1.0, Soy=0.7, Wheat=0.5
    base_yield = jnp.array([0.0, 1.0, 0.7, 0.5])[crop_type]
    
    # Penalties
    # If Nitrogen is low (<0.3), Corn yield drops drastically
    nutrient_factor = jnp.where((crop_type == 1) & (nitrogen < 0.3), 0.2, 1.0)
    
    # If Pests are high (>0.5), Yield drops
    pest_penalty = jnp.where(pests > 0.5, 0.4, 0.0)
    
    step_yield = base_yield * nutrient_factor - pest_penalty
    step_yield = jnp.maximum(step_yield, 0.0) # Yield can't be negative
    
    # Update Soil State for next season
    # Nitrogen Change
    n_change = jnp.array([0.1, -0.3, 0.2, -0.1])[crop_type]
    
    # Pest Change (Corn attracts pests, Fallow kills them)
    p_change = jnp.array([-0.3, 0.2, 0.0, -0.1])[crop_type]
    
    # Apply changes
    new_n = jnp.clip(soil[0] + n_change, 0.0, 1.0)
    new_p = jnp.clip(soil[4] + p_change, 0.0, 1.0)
    
    # Reconstruct soil vector (keeping indices 1,2,3 constant for simplicity)
    new_soil = soil.at[0].set(new_n).at[4].set(new_p)
    
    return (new_soil, total_yield + step_yield), None

@jax.jit
def evaluate_schedule(schedule, initial_soil):
    """
    Runs the simulation for a full sequence of crops (e.g., 5 years).
    """
    # Scan is like a fast 'for loop' in JAX
    final_state, _ = jax.lax.scan(step_field, (initial_soil, 0.0), schedule)
    
    final_soil, total_yield = final_state
    
    # --- POLICY CONSTRAINTS ---
    # Penalty for Monoculture (planting same crop back-to-back)
    # We check if schedule[t] == schedule[t-1]
    diffs = schedule[1:] - schedule[:-1]
    has_monoculture = jnp.sum(diffs == 0) # Count how many times crop didn't change
    
    # Heavy penalty if they plant Corn (1) back-to-back
    penalty = has_monoculture * 0.5
    
    return total_yield - penalty

# Vectorize: This function can now take 50,000 schedules at once!
batch_evaluate = jax.vmap(evaluate_schedule, in_axes=(0, None))

def run_optimization():
    print(f"🚜 Starting JAX Optimization for {NUM_SAMPLES} schedules...")
    
    # 1. Define Initial State of a Field (Low Nitrogen, Medium Pests)
    # [N, P, K, Moisture, Pests]
    initial_soil = jnp.array([0.2, 0.5, 0.5, 0.6, 0.1])
    print(f"Initial Soil State: Low Nitrogen ({initial_soil[0]}), Low Pests ({initial_soil[4]})")
    
    # 2. Generate Random Schedules (Integers 0-3)
    key = jax.random.PRNGKey(42)
    random_schedules = jax.random.randint(key, (NUM_SAMPLES, NUM_YEARS), 0, 4)
    
    # 3. Run Optimization (Timed)
    start_time = time.time()
    
    # First run compiles the code (JIT), subsequent runs are instant
    scores = batch_evaluate(random_schedules, initial_soil)
    
    # Block until ready to measure true speed
    scores.block_until_ready()
    
    end_time = time.time()
    
    # 4. Find Best Result
    best_idx = jnp.argmax(scores)
    best_score = scores[best_idx]
    best_schedule = random_schedules[best_idx]
    
    crop_names = ["Fallow", "Corn", "Soy", "Wheat"]
    human_readable_schedule = [crop_names[i] for i in best_schedule]
    
    print(f"\n✅ Optimization Complete in {end_time - start_time:.4f} seconds.")
    print(f"🏆 Best Score: {best_score:.4f}")
    print(f"📅 Optimal Rotation: {human_readable_schedule}")
    
    # Analysis
    print("\n--- Analysis ---")
    print("Why this schedule?")
    if human_readable_schedule[0] == "Soy":
        print("- Started with Soy to fix the Nitrogen deficiency.")
    if "Corn" in human_readable_schedule:
        print("- Planted Corn only after soil was healthy.")
    if "Fallow" in human_readable_schedule:
        print("- Used Fallow to break pest cycles.")

if __name__ == "__main__":
    run_optimization()