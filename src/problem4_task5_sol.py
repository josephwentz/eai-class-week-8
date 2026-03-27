import random
from typing import Dict, Tuple

# Task 5

### Defining the MDP

# Grid dimensions
WIDTH, HEIGHT = 4, 4
# Terminal states and their rewards
GOAL = (4, 4)
HAZARD1 = (4, 3)
HAZARD2 = (2, 3)
TERMINALS = {GOAL: +1.0, HAZARD1: -1.0, HAZARD2: -1.0}
# Living reward for non-terminal states
LIVING_REWARD = -0.04
# All states: every grid cell
STATES = [(x, y) for x in range(1, WIDTH + 1) for y in range(1, HEIGHT + 1)]
# Actions and their (dx, dy) displacements
ACTIONS = {
    "North": (0, 1),
    "South": (0, -1),
    "East": (1, 0),
    "West": (-1, 0),
}

# Reward function

def reward(state):
    """R(s): immediate reward for being in state s."""
    if state in TERMINALS:
        return TERMINALS[state]
    return LIVING_REWARD

### Transition model
# Perpendicular moves

def get_perpendicular(action):
    """Return the two actions perpendicular to the given action."""
    if action in ("North", "South"):
        return ["West", "East"]
    else:
        return ["North", "South"]
    
# Attempting a move

def attempt_move(state, action):
    """Return the state that results from attempting to move in the
    given direction. If the move would leave the grid, return the
    original state (the robot stays put)."""
    dx, dy = ACTIONS[action]
    nx, ny = state[0] + dx, state[1] + dy
    if 1 <= nx <= WIDTH and 1 <= ny <= HEIGHT:
        return (nx, ny)
    return state  # hit a wall, stay in place

# Full transition function

def transitions(state, action):
    """T(s' | s, a): return a dict {s': probability} for all reachable
    states s' when taking action a in state s."""
    if state in TERMINALS:
        return {}  # no transitions from terminal states
    # Intended direction (80%) and two perpendicular drifts (10% each)
    outcomes = {}
    intended = attempt_move(state, action)
    outcomes[intended] = outcomes.get(intended, 0) + 0.8
    for perp in get_perpendicular(action):
        drifted = attempt_move(state, perp)
        outcomes[drifted] = outcomes.get(drifted, 0) + 0.1
    return outcomes

### Value iteration

def value_iteration(gamma=0.99, epsilon=1e-6):
    """Run value iteration and return the converged value function
    and the number of iterations."""
    # Initialize V(s) = 0 for all states
    V = {s: 0.0 for s in STATES}
    iteration = 0
    while True:
        V_new = {}
        delta = 0  # track the largest change
        for s in STATES:
            if s in TERMINALS:
                V_new[s] = reward(s)  # terminal values are fixed
                continue
            # Bellman update: V(s) = R(s) + gamma * max_a sum_s' T(s'|s,a) V(s')
            best_value = float("-inf")
            for a in ACTIONS:
                expected = sum(
                    prob * V[s_next]
                    for s_next, prob in transitions(s, a).items()
                )
                best_value = max(best_value, expected)
            V_new[s] = reward(s) + gamma * best_value
            delta = max(delta, abs(V_new[s] - V[s]))
        V = V_new
        iteration += 1
        if delta < epsilon:
            break
    return V, iteration

### Extracting the policy

def extract_policy(V, gamma=0.99):
    """Compute the optimal policy from a converged value function."""
    policy = {}
    for s in STATES:
        if s in TERMINALS:
            policy[s] = None  # no action in terminal states
            continue
        best_action = None
        best_value = float("-inf")
        for a in ACTIONS:
            expected = sum(
                prob * V[s_next]
                for s_next, prob in transitions(s, a).items()
            )
            value = reward(s) + gamma * expected
            if value > best_value:
                best_value = value
                best_action = a
        policy[s] = best_action
    return policy

### Displaying the results

ARROWS = {"North": "\u2191", "South": "\u2193", "East": "\u2192", "West": "\u2190"} # Uses unicode to get arrows
def display_grid(V, policy):
    """Print the value function and policy as grids."""
    print("Value function V*:")
    for y in range(HEIGHT, 0, -1):
        row = []
        for x in range(1, WIDTH + 1):
            s = (x, y)
            row.append(f"{V[s]:7.3f}")
        print("  ".join(row))
    print("\nOptimal policy:")
    for y in range(HEIGHT, 0, -1):
        row = []
        for x in range(1, WIDTH + 1):
            s = (x, y)
            if s == GOAL:
                row.append("  GOAL ")
            elif s == HAZARD1 or s == HAZARD2:
                row.append("  HAZD ")
            else:
                row.append(f"   {ARROWS[policy[s]]}   ")
        print("".join(row))

def simulate_step(state: Tuple[int, int], action: str) -> Tuple[int, int]:
    transition = transitions(state, action)
    states = list(transition.keys())
    probs = list(transition.values())
    return random.choices(states, weights=probs, k=1)[0]

def run_episode(policy: Dict, start = (1, 1), max_steps = 100):
    total_reward = 0.0
    states_visited = [start]
    s = start
    while True:
        a = policy[s] # Get action for current state from policy
        s = simulate_step(s, a) # Update state to new state from simulate_step function
        total_reward += reward(s) # Update reward
        states_visited.append(s) # Update trajectory
        step_count = len(states_visited) - 1 
        if s == GOAL:
            result = "GOAL"
            break
        elif s == HAZARD1 or s == HAZARD2:
            result = "HAZARD"
            break
        elif step_count == max_steps:
            result = "TIMEOUT"
            break
    return states_visited, total_reward, result

V, num_iterations = value_iteration(gamma=0.99)
policy = extract_policy(V, gamma=0.99)
print(f"Converged in {num_iterations} iterations.\n")
display_grid(V, policy)

goals = 0
hazards = 0
all_rewards = 0
for i in range(1000):
    trajectory, reward_i, result = run_episode(policy)
    all_rewards += reward_i
    if result == "GOAL":
        goals += 1
    elif result == "HAZARD":
        hazards += 1

# Results
average_reward = all_rewards / 1000
goal_frac = goals / 1000
hazd_frac = hazards / 1000

print(f'Results from the optimal policy - \n\
    Fraction of goals reached: {goal_frac:7.3f} \n\
    Fraction of hazards reached: {hazd_frac:7.3f} \n\
    Average reward: {average_reward:7.3f} \n')

"""
Results for Task 5:

Converged in 42 iterations.

Value function V*:
  0.539    0.624    0.886    1.000
  0.320   -1.000    0.463   -1.000
  0.260    0.215    0.369    0.209
  0.211    0.243    0.300    0.243

Optimal policy:
   →      →      →     GOAL
   ↑     HAZD    ↑     HAZD
   ↑      ↓      ↑      ↓
   ↑      →      ↑      ←

Results from the optimal policy -
    Fraction of goals reached:   0.764
    Fraction of hazards reached:   0.236
    Average reward:   0.287

Compare to the previous policy:
Converged in 42 iterations.

Value function V*:
  0.539    0.624    0.886    1.000
  0.320   -1.000    0.463   -1.000
  0.260    0.215    0.369    0.209
  0.211    0.243    0.300    0.243

Optimal policy:
   →      →      →     GOAL
   ↑     HAZD    ↑     HAZD
   ↑      ↓      ↑      ↓
   ↑      →      ↑      ←
Results from the optimal policy -
    Fraction of goals reached:   0.764
    Fraction of hazards reached:   0.236
    Average reward:   0.287

Compare to the previous policy:

Converged in 45 iterations.

Value function V*:
  0.777    0.844    0.915    1.000
  0.724    0.772    0.727   -1.000
  0.669    0.703    0.654    0.495
  0.614    0.636    0.594    0.532

Optimal policy:
   →      →      →     GOAL
   ↑      ↑      ←     HAZD
   ↑      ↑      ↑      ↓
   ↑      ↑      ↑      ←

The agent's behavior changes at (3, 3), (1, 2), and (2, 2). The agent 
moves south of the hazards to avoid drifting into them. The goal-reach
rate decreases from 100% to 76.4%.

"""