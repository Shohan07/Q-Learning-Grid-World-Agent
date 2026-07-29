# =============================================================================
# 1.1 Preamble and Library Imports
# =============================================================================
# This script implements a Q-learning agent to solve a 5x5 grid world
# navigation problem. The agent learns an optimal policy to navigate from a
# start state to a goal state, avoiding obstacles and utilizing special tiles.
#
# Imported Libraries:
# - numpy: For efficient numerical operations, primarily for initializing and
#          updating the Q-table, which is represented as a multi-dimensional array.
# - random: Used for the probabilistic action selection in the Epsilon-Greedy
#           policy, allowing the agent to explore the environment.
# - collections.deque: A double-ended queue used for efficiently storing and
#                      managing a sliding window of recent episode rewards to
#                      check for convergence.
# =============================================================================

import numpy as np
import random
from collections import deque

# =============================================================================
# 1.2 Environment Configuration
# =============================================================================
# Define the structure and rules of the 5x5 grid world environment.
# The grid is represented as a 1D array of states, indexed from 0 to 24.

# Grid dimensions.
N_ROWS = 5
N_COLS = 5

# The total number of unique states in the environment (5x5 = 25).
STATE_SIZE = N_ROWS * N_COLS

# The number of possible actions the agent can take from any state.
# 0: North, 1: South, 2: East, 3: West.
ACTION_SIZE = 4

# Define key locations in the grid using their state index.
START_STATE = 5    # The agent's starting position at cell [2,1].
GOAL_STATE = 24    # The target destination for the agent at cell [5,5].
JUMP_START = 8     # A special state that teleports the agent from cell [2,4].
JUMP_END = 18      # The destination of the teleportation at cell [4,4].

# A list of impassable states that act as walls or obstacles.
WALL_STATES = [12, 13, 14, 17]

# A human-readable mapping of action indices to their directions.
ACTIONS = ['North', 'South', 'East', 'West']

# =============================================================================
# 1.3 State Transition and Reward Logic
# =============================================================================
def get_next_state_and_reward(state, action):
    """
    Computes the next state and reward based on the current state and action.
    This function encapsulates the environment's dynamics, defining the transition
    probabilities T(s, a, s') and the reward function R(s, a).

    Args:
        state (int): The current state index of the agent.
        action (int): The action index taken by the agent.

    Returns:
        tuple: A tuple containing the next_state (int) and the reward (float).
    """
    # Handle the terminal state. If the agent is already at the goal,
    # any action results in no movement and zero reward.
    if state == GOAL_STATE:
        return state, 0

    # Rule 4: Implement the special jump mechanic. If the agent is on the
    # JUMP_START state, any action teleports it to JUMP_END with a +5 reward.
    if state == JUMP_START:
        return JUMP_END, 5

    # Convert the 1D state index to 2D grid coordinates for movement calculation.
    row, col = divmod(state, N_COLS)
    next_row, next_col = row, col

    # Calculate the tentative next position based on the chosen action.
    # Boundary conditions are checked to prevent moving off the grid.
    if action == 0:    # North
        next_row = max(row - 1, 0)
    elif action == 1:  # South
        next_row = min(row + 1, N_ROWS - 1)
    elif action == 2:  # East
        next_col = min(col + 1, N_COLS - 1)
    elif action == 3:  # West
        next_col = max(col - 1, 0)

    # Convert the new 2D coordinates back to a 1D state index.
    next_state = next_row * N_COLS + next_col

    # Rule 5: Handle wall collisions. If the calculated next_state is a wall,
    # the agent remains in its current state and receives a -1 penalty.
    if next_state in WALL_STATES:
        return state, -1

    # Rule 3: Check for goal achievement. If the next_state is the goal,
    # provide a high positive reward of +10.
    if next_state == GOAL_STATE:
        return next_state, 10

    # Rule 6: Apply a standard step penalty. For any other valid move that
    # is not a wall collision or goal achievement, a small penalty of -1 is
    # applied to encourage the agent to find the shortest path.
    return next_state, -1

# =============================================================================
# 1.4 Q-Learning Hyperparameter Initialization
# =============================================================================
# Set the hyperparameters that control the training process.

# The total number of simulation episodes to run for training.
n_episodes = 100
max_steps_per_episode = 1000

# Learning Rate (alpha): Determines the extent to which newly acquired
# information overrides old information. A value of 1.0 means new Q-values
# completely replace the old ones.
learning_rate = 1.0

# Discount Rate (gamma): Balances the importance of immediate versus future
# rewards. A value of 0.9 means future rewards are valued slightly less
# than immediate rewards.
discount_rate = 0.9

# Epsilon-Greedy Exploration Parameters:
# Epsilon controls the trade-off between exploration (trying random actions)
# and exploitation (choosing the best-known action).
epsilon = 1.0          # Initial exploration rate (starts at 100%).
max_epsilon = 1.0      # The maximum value of epsilon.
min_epsilon = 0.01     # The minimum value of epsilon to ensure some exploration.
epsilon_decay_rate = 0.05  # Rate at which epsilon decreases over episodes.

# =============================================================================
# 1.5 Q-Table and Performance Tracking Setup
# =============================================================================
# Initialize the data structures required for learning and evaluation.

# The Q-table is a STATE_SIZE x ACTION_SIZE matrix that stores the learned
# action-value function, Q(s, a). It is initialized with all zeros.
q_table = np.zeros((STATE_SIZE, ACTION_SIZE))

# A deque to store the total rewards of the last 30 episodes. This acts as
# a sliding window to calculate a moving average for the convergence check.
recent_rewards = deque(maxlen=30)
episode_rewards = []

# =============================================================================
# 1.6 The Q-Learning Training Algorithm
# =============================================================================
print(f"Training started (Start: {START_STATE}, Goal: {GOAL_STATE})...")

# The main training loop, iterating over a fixed number of episodes.
for episode in range(n_episodes):
    # Initialize the environment for a new episode.
    state = START_STATE
    total_reward = 0
    done = False

    # Inner loop for each step within an episode.
    for step in range(max_steps_per_episode):
        # --- Action Selection (Epsilon-Greedy Policy) ---
        # With probability epsilon, choose a random action (exploration).
        if random.uniform(0, 1) < epsilon:
            action = random.randint(0, ACTION_SIZE - 1)
        # Otherwise, choose the action with the highest Q-value for the current
        # state (exploitation).
        else:
            action = np.argmax(q_table[state, :])

        # --- Environment Interaction ---
        # The agent takes the chosen action and observes the outcome.
        next_state, reward = get_next_state_and_reward(state, action)

        # --- Q-Table Update (Bellman Equation) ---
        # This is the core of the Q-learning algorithm:
        # Q(s,a) = Q(s,a) + alpha * [r + gamma * max_a'(Q(s',a')) - Q(s,a)]

        # To implement `max_a'(Q(s',a'))`, we find the action with the highest Q-value
        # in the next state and use its value. This is equivalent to `np.max(q_table[next_state, :])`.
        best_next_action = np.argmax(q_table[next_state, :])
        td_target = reward + discount_rate * q_table[next_state, best_next_action]

        # For a terminal state (the goal), there is no future value, so the
        # TD target is simply the immediate reward.
        if next_state == GOAL_STATE:
            td_target = reward

        # Calculate the TD error: the difference between the TD target and the
        # current Q-value estimate.
        td_error = td_target - q_table[state, action]

        # Update the Q-value for the (state, action) pair using the TD error
        # and the learning rate.
        q_table[state, action] += learning_rate * td_error

        # --- State Transition ---
        # Update the current state to the next state for the following step.
        state = next_state
        total_reward += reward

        # If the goal is reached, end the current episode.
        if state == GOAL_STATE:
            done = True
            break

    # --- Post-Episode Logic ---
    # Decrease epsilon after each episode to shift from exploration to exploitation.
    # The exponential decay ensures that exploration is high initially and gradually reduces.
    epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-epsilon_decay_rate * episode)

    # Store the episode's total reward in the deque to update the moving average.
    episode_rewards.append(total_reward)
    recent_rewards.append(total_reward)
    avg_recent_reward = sum(recent_rewards) / len(recent_rewards)

    # Log training progress every 10 episodes.
    if (episode + 1) % 10 == 0:
        print(f"Episode {episode+1}: Reward = {total_reward}, Avg (last 30) = {avg_recent_reward:.2f}")

    # Early stopping condition: if the moving average reward exceeds a threshold,
    # assume the agent has converged on a good policy and terminate training.
    if len(recent_rewards) == 30 and avg_recent_reward > 10:
        print(f"\nStopping Early! Converged at Episode {episode+1} with Avg Reward {avg_recent_reward:.2f}")
        break

print("Training finished.\n")

import seaborn as sns
import matplotlib.pyplot as plt

# =============================================================================
# 1.7 Results Visualization
# =============================================================================
print("\nGenerating State Value Heatmap...")

# The state-value function V(s) is derived from the learned Q-table.
# It represents the expected return from being in state s and following the
# optimal policy thereafter. It is calculated as V(s) = max_a Q(s, a).
value_grid = np.zeros((N_ROWS, N_COLS))

# A boolean mask is created to visually block out the wall states on the heatmap.
wall_mask = np.zeros((N_ROWS, N_COLS), dtype=bool)

for r in range(N_ROWS):
    for c in range(N_COLS):
        idx = r * N_COLS + c
        if idx in WALL_STATES:
            wall_mask[r, c] = True
            value_grid[r, c] = np.nan
        else:
            # For non-wall states, calculate the value V(s).
            value_grid[r, c] = np.max(q_table[idx, :])

# Set up the matplotlib figure for plotting.
plt.figure(figsize=(7, 5))
plt.title(f"State Values V(s) after {n_episodes} Episodes")

# Use seaborn.heatmap to create the visualization.
# - annot=True: Displays the numerical value in each cell.
# - cmap="RdYlGn": A Red-Yellow-Green color map where green indicates high value.
# - mask=wall_mask: Applies the wall mask to hide values for obstacle states.
ax = sns.heatmap(value_grid,
                annot=True,
                fmt=".1f",
                cmap="RdYlGn",
                center=0,
                mask=wall_mask,
                linewidths=1,
                linecolor='black',
                cbar_kws={'label': 'Max Q-Value'})

# Set the background color for masked cells (walls) to black.
ax.set_facecolor('black')
ax.set_facecolor("black")

# Add text labels for 'START' and 'GOAL' states to enhance readability.
# Coordinates are (x, y) where x is column, y is row.
plt.text(0.5, 1.8, "START", color="red", ha="center", va="center", weight="bold", fontsize=10)
plt.text(4.5, 4.8, "GOAL", color="blue", ha="center", va="center", weight="bold", fontsize=10)

# Display the generated plot.
plt.show()

# =============================================================================
# 1.8 Final Policy Extraction
# =============================================================================
print("\nFinal Policy (Best Action):")

# Define symbols to represent the four possible actions for a clear visual policy.
policy_symbols = ['↑', '↓', '→', '←']  # North, South, East, West

# Iterate through each state in the grid to determine the optimal action.
for r in range(N_ROWS):
    row_str = "|"
    for c in range(N_COLS):
        idx = r * N_COLS + c
        # Represent walls, goal, and policy actions with specific characters.
        if idx in WALL_STATES:
            row_str += "##| "
        elif idx == GOAL_STATE:
            row_str += "G |"
        else:
            # The optimal policy for a state is the action with the highest Q-value.
            # This is found using np.argmax on the corresponding row of the Q-table.
            best_action = np.argmax(q_table[idx, :])
            row_str += policy_symbols[best_action] + " | "
    print(row_str)