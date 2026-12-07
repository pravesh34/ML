# MDP: S0, S1, Goal
# Actions: Right, Exit, Left
# Transitions: (prob, next_state, reward)

MDP = {
    "S0": {
        "Right": [(1.0, "S1", 0)],
        "Exit":  [(1.0, "Goal", 2)]
    },
    "S1": {
        "Left":  [(1.0, "S0", 0)],
        "Exit":  [(1.0, "Goal", 10)]
    },
    "Goal": {}
}

def action_value(state, action, values, gamma):
    total = 0.0
    for prob, next_state, reward in MDP[state][action]:
        total += prob * (reward + gamma * values[next_state])
    return total

def policy_evaluation(policy, values, gamma, theta=1e-8):
    while True:
        delta = 0.0
        for state in policy:
            old = values[state]
            values[state] = action_value(state, policy[state], values, gamma)
            delta = max(delta, abs(old - values[state]))
        if delta < theta:
            return values

def policy_iteration(gamma=0.9):
    values = {s: 0.0 for s in MDP}
    policy = {s: list(MDP[s].keys())[0] for s in MDP if MDP[s]}
    
    while True:
        values = policy_evaluation(policy, values, gamma)
        stable = True
        for state in policy:
            old_action = policy[state]
            best_action = old_action
            best_val = action_value(state, old_action, values, gamma)
            for action in MDP[state]:
                q = action_value(state, action, values, gamma)
                if q > best_val:
                    best_action = action
                    best_val = q
            policy[state] = best_action
            if best_action != old_action:
                stable = False
        if stable:
            return values, policy

gamma = float(input("Discount factor [0.9]: ").strip() or "0.9")
if not 0 <= gamma < 1:
    raise ValueError("Discount factor must be in [0, 1)")

values, policy = policy_iteration(gamma)

print("Optimal Values and Policy:")
for state in MDP:
    action = policy.get(state, "Terminal")
    print(f"{state}: V = {values[state]:.6f}, Action = {action}")
