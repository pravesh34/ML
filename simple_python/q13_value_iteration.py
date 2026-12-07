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

def value_iteration(gamma=0.9, theta=1e-8):
    values = {s: 0.0 for s in MDP}
    
    while True:
        delta = 0.0
        for state, actions in MDP.items():
            if not actions:
                continue
            old = values[state]
            values[state] = max(action_value(state, a, values, gamma) for a in actions)
            delta = max(delta, abs(old - values[state]))
        if delta < theta:
            break
    
    policy = {}
    for state, actions in MDP.items():
        if actions:
            policy[state] = max(actions, key=lambda a: action_value(state, a, values, gamma))
    
    return values, policy

gamma = float(input("Discount factor [0.9]: ").strip() or "0.9")
if not 0 <= gamma < 1:
    raise ValueError("Discount factor must be in [0, 1)")

values, policy = value_iteration(gamma)

print("Optimal Values and Policy:")
for state in MDP:
    action = policy.get(state, "Terminal")
    print(f"{state}: V = {values[state]:.6f}, Action = {action}")
