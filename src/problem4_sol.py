import random
from typing import Tuple, Dict, List, Optional
from warehouse_value_iteration import LIVING_REWARD, WIDTH, HEIGHT, ACTIONS, \
                            attempt_move, get_perpendicular, reward, transitions, \
                            TERMINALS, value_iteration, extract_policy, display_grid, \
                            GOAL, HAZARD, STATES

### Problem 4.4 Solution

# Task 1: Simulate step function

"""
QUICK TEST FOR TRANSITIONS FUNCTION

transitions = transitions((3, 1), "North")
locs = list(transitions.keys())
weights = list(transitions.values())
print(random.choices(locs, weights=weights, k=1))
"""

def simulate_step(state: Tuple[int, int], action: str) -> Tuple[int, int]:
    transition = transitions(state, action)
    states = list(transition.keys())
    probs = list(transition.values())
    return random.choices(states, weights=probs, k=1)[0]

"""
TEST IF DISTRIBUTION IS RIGHT

up = 0
left = 0
right = 0
while up + right + left < 10:
    step = simulate_step((3, 1), "North")
    if step == (3, 2):
        up += 1
    elif step == (2, 1):
        left += 1
    elif step == (4, 1):
        right += 1
print(up, left, right)

seems good enough!
7 1 2
6 3 1
10 0 0 
9 1 0
9 0 1
5 3 2
"""

# Task 2: Agent Loop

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
        elif s == HAZARD:
            result = "HAZARD"
            break
        elif step_count == max_steps:
            result = "TIMEOUT"
            break
    return states_visited, total_reward, result

V, _ = value_iteration(gamma=0.99)
policy = extract_policy(V, gamma = 0.99)

# I need to run 1000 tests and count how many times it reaches the GOAL, 
# the HAZARD, and find the average reward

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
# This reports that it reaches the goal 100% of the time, with an average reward 
# around 0.72 each time.
# I cannot find any issues with my code, but the agent NEVER reaches the hazard. 
# It only ever finds the goal. Even if I do "while True" with the condition that 
# it breaks when it reaches the hazard once, it never breaks. If I look through 
# the trajectory, it drifts quite a bit, but somehow never in to the hazard. I 
# am not sure how this can be, but it seems right. I will reassess after 
# completing the problem and reviewing the solution.

# Task 3: Comparison with a naive (greedy) policy

def greedy_policy(states: List[Tuple], goal: Tuple[int, int]):
    policy = {}
    for s in states:
        x, y = s
        if x < goal[0]:
            action = "East"
        elif x > goal[0]:
            action = "West"
        elif y < goal[1]:
            action = "North"
        elif y > goal[1]:
            action = "South"
        policy[s] = action
    return policy

greedy_policy = greedy_policy(STATES, GOAL)
"""
Greedy policy:
   →      →      →     GOAL
   →      →      →     HAZD
   →      →      →      ↑
   →      →      →      ↑
"""

goals = 0
hazards = 0
all_rewards = 0
for i in range(1000):
    trajectory, reward_i, result = run_episode(greedy_policy)
    all_rewards += reward_i
    if result == "GOAL":
        goals += 1
    elif result == "HAZARD":
        hazards += 1

# Results
average_reward = all_rewards / 1000
goal_frac = goals / 1000
hazd_frac = hazards / 1000

print(f'Results from the greedy policy - \n\
    Fraction of goals reached: {goal_frac:7.3f} \n\
    Fraction of hazards reached: {hazd_frac:7.3f} \n\
    Average reward: {average_reward:7.3f} \n')

"""
Results from the optimal policy - 
Fraction of goals reached:   1.000
Fraction of hazards reached:   0.000
Average reward:   0.720

Results from the greedy policy - 
Fraction of goals reached:   0.014
Fraction of hazards reached:   0.986
Average reward:  -1.176

I think this would depend on whether we prioritized going North over East, 
but the greedy policy will always be worse.
"""

# Task 4: Discount factor experiment

gammas = [0.1, 0.5, 0.9, 0.99]

for gamma in gammas:
    V, _ = value_iteration(gamma = gamma)
    policy = extract_policy(V, gamma = gamma)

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

    print(f'Results from a discount factor of {gamma}: \n\
        Fraction of goals reached: {goal_frac:7.3f} \n\
        Fraction of hazards reached: {hazd_frac:7.3f} \n\
        Average reward: {average_reward:7.3f} \n')
    
"""
Results from a discount factor of 0.1: 
        Fraction of goals reached:   1.000
        Fraction of hazards reached:   0.000
        Average reward:   0.722

Results from a discount factor of 0.5: 
        Fraction of goals reached:   0.983
        Fraction of hazards reached:   0.017
        Average reward:   0.710

Results from a discount factor of 0.9: 
        Fraction of goals reached:   0.977
        Fraction of hazards reached:   0.023
        Average reward:   0.696

Results from a discount factor of 0.99: 
        Fraction of goals reached:   1.000
        Fraction of hazards reached:   0.000
        Average reward:   0.723

This is bizarre to me. The agent consistently avoids the hazard even with a small discount factor.
"""

# Task 5: A harder warehouse is in another file
