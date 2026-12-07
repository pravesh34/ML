def action_value(mdp, state, action, values, gamma):
    total = 0.0
    for probability, next_state, reward in mdp[state][action]:
        total += probability * (reward + gamma * values[next_state])
    return total


def value_iteration(mdp, gamma=0.9, theta=1e-8):
    values = {state: 0.0 for state in mdp}

    # Bellman optimality updates until values converge.
    while True:
        delta = 0.0
        for state, actions in mdp.items():
            if not actions:
                continue
            old = values[state]
            values[state] = max(action_value(mdp, state, action, values, gamma)
                                for action in actions)
            delta = max(delta, abs(old - values[state]))
        if delta < theta:
            break

    # Extract the greedy policy using the converged values.
    policy = {}
    for state, actions in mdp.items():
        if actions:
            policy[state] = max(actions, key=lambda action:
                                action_value(mdp, state, action, values, gamma))

    return values, policy


# Each transition is (probability, next state, immediate reward).
# An empty action dictionary denotes a terminal state (value = 0).
# Edit this dictionary to match the MDP given in the question.
mdp = {
    "S0": {
        "Right": [(1.0, "S1", 0)],
        "Exit": [(1.0, "Goal", 2)]
    },
    "S1": {
        "Left": [(1.0, "S0", 0)],
        "Exit": [(1.0, "Goal", 10)]
    },
    "Goal": {}
}

gamma = float(input("Discount factor [0.9]: ").strip() or "0.9")
if not 0 <= gamma < 1:
    raise ValueError("Discount factor must be in [0, 1)")

values, policy = value_iteration(mdp, gamma)

print("Optimal state values and policy:")
for state in mdp:
    print(state, "V =", round(values[state], 6),
          "Action =", policy.get(state, "Terminal"))
