import numpy as np
import matplotlib.pyplot as plt

num_states = 5
num_actions = 2 
num_runs = 5   

explore_threshold = 10
R_MAX = 1.0
gamma = 0.99
 
max_steps = 80000
block_size = 200


def get_rmax(action, state, state_action_counts, reward_sums, transition_counts):
    """"""

    if state_action_counts[action, state] < explore_threshold:
        p_hallucinated = np.zeros(num_states)
        p_hallucinated[state] = 1.0 
        return R_MAX, p_hallucinated
    
    else:
        return reward_sums[action, state] /state_action_counts[action, state], transition_counts[action, state] / state_action_counts[action, state]

def step(state, action):
    """moves agent 1 step"""
    probability = estimated_transition_probability[action, state]
    next_state = np.random.choice(num_states, p=probability)
    return next_state, estimated_reward[action, state, next_state]


def policy_eval(policy_prob, state_action_counts, reward_sums, transition_counts):
    """Compute the state-value function for the current policy"""
    V = np.zeros(num_states)
    threshold = 1e-2
    while(True):
        V_old = V.copy()
        for state in range(num_states):
            new_v = 0
            for action in range(num_actions):
                r, probability = get_rmax(action, state, state_action_counts, reward_sums, transition_counts)
                new_v += policy_prob[state, action] * (r + gamma * np.dot(probability, V_old))
            V[state] = new_v
        if np.max(np.abs(V - V_old)) < threshold:
            break
    return V


def policy_improvement(policy, state_values, action_counts, reward_sums, transitions):
    """Update policy with respect to the current value function"""
    
    is_policy_stable = True

    for s in range(num_states):
        old_action = np.argmax(policy[s])
        action_utilities = []

        for a in range(num_actions):
            reward, next_state_probability = get_rmax(a, s, action_counts, reward_sums, transitions)
            expected_utility = reward + (gamma * np.dot(next_state_probability, state_values))
            action_utilities.append(expected_utility)

        best_action = np.argmax(action_utilities)
        new_probabilities = np.zeros(num_actions)
        new_probabilities[best_action] = 1.0
        policy[s] = new_probabilities

        if old_action != best_action:
            is_policy_stable = False
            
    return is_policy_stable

all_runs_history = []
window_size = 15
convergence_threshold = 0.005



for num_states in range(num_states,21,5):
    
    estimated_transition_probability = np.zeros((num_actions, num_states, num_states))

    estimated_reward = np.zeros((num_actions, num_states, num_states))

    # right
    for state in range(num_states): #figure in asg has 6 states, but we test with 5?
        print(state)
        if state == 0: 
            estimated_transition_probability[1, 0, 0] = 0.4
            estimated_transition_probability[1, 0, 1] = 0.6

        elif state == num_states - 1: 
            estimated_transition_probability[1, state, state-1]= 0.4
            estimated_transition_probability[1, state, state] = 0.6
            estimated_reward[1, state, state] = 1.0 

        else: 
            estimated_transition_probability[1, state, state-1] = 0.05
            estimated_transition_probability[1, state, state] = 0.6
            estimated_transition_probability[1, state, state+1] = 0.35

    #left
    for state in range(num_states):
        next_state = max(0, state - 1)
        estimated_transition_probability[0, state, next_state] = 1.0
        if state == 0: 
            estimated_reward[0, 0, 0] = 5/1000 

    for run in range(num_runs):
        transition_counts = np.zeros((num_actions, num_states, num_states))
        reward_sums = np.zeros((num_actions, num_states))
        state_action_counts = np.zeros((num_actions, num_states))
        policy_prob = np.full((num_states, num_actions), 0.5)
        
        state = 0
        current_run_rewards = []
        current_block_reward = 0
        
        for episode in range(max_steps):
            action = np.argmax(policy_prob[state])
            next_state, reward = step(state, action)
            transition_counts[action, state, next_state] += 1
            reward_sums[action, state] += reward
            state_action_counts[action, state] += 1
            
            state = next_state
            current_block_reward += reward
            



            if episode % 200 == 0:
                #print(state)
                #print(reward_sums)
                V = policy_eval(policy_prob, state_action_counts, reward_sums, transition_counts) 
                convergence = policy_improvement(policy_prob, V, state_action_counts, reward_sums, transition_counts)
            
            if episode % block_size == 0 and episode > 0:
                avg_rew = current_block_reward / block_size
                current_run_rewards.append(avg_rew)
                current_block_reward = 0
                

                if len(current_run_rewards) > (window_size * 2):
                    recent_avg = np.mean(current_run_rewards[-window_size:])
                    prev_avg = np.mean(current_run_rewards[-2*window_size : -window_size])
                    if np.abs(recent_avg - prev_avg) < convergence_threshold and convergence:# stable policy and little change in recent reward avg
                        print("Optimal strategy found. Stopping.")
                        
                        break
        
        all_runs_history.append(current_run_rewards)
        print("Run "+str(run+1)+" finished in: " +str(len(current_run_rewards) * block_size)+" steps")
        




    final_matrix = []
    max_len_needed = max(len(run) for run in all_runs_history) 
    for run_data in all_runs_history:
        padding = [run_data[-1]] * (max_len_needed - len(run_data))
        final_matrix.append(run_data + padding)

    mean_rewards = np.average(final_matrix, axis=0)
    steps = np.arange(len(mean_rewards)) * block_size
    plt.plot(steps, mean_rewards, label='R-MAX Mean Reward with river length '+str(num_states), linewidth=2)


#plt.figure(figsize=(10, 6))


plt.title("R-MAX Learning Curve")
plt.xlabel("Total Time Steps")
plt.ylabel("Avg Reward (per "+str(block_size)+" steps)")
plt.ylabel("Avg Reward (per "+str(block_size)+" steps) ")
plt.xlim(0, steps[-1]) 

plt.legend()
plt.savefig('learning-curve.png')

plt.show()
