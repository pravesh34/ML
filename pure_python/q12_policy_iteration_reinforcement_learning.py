def action_value(mdp, state, action, values, gamma):
    total = 0.0
    for probability, next_state, reward in mdp[state][action]:
        total += probability * (reward + gamma * values[next_state])
    return total


def policy_evaluation(mdp, policy, values, gamma, theta):
    while True:
        delta = 0.0
        for state in mdp:
            if state not in policy:
                continue
            old = values[state]
            values[state] = action_value(mdp, state, policy[state], values, gamma)
            delta = max(delta, abs(old - values[state]))
        if delta < theta:
            return values


def policy_iteration(mdp, gamma=0.9, theta=1e-8):
    values = {state: 0.0 for state in mdp}
    policy = {state: next(iter(actions)) for state, actions in mdp.items() if actions}

    while True:
        # Evaluate the current policy.
        values = policy_evaluation(mdp, policy, values, gamma, theta)
        stable = True

        # Improve the policy by choosing the best action in each state.
        for state in policy:
            old_action = policy[state]
            best_action = old_action
            best_value = action_value(mdp, state, old_action, values, gamma)
            for action in mdp[state]:
                q = action_value(mdp, state, action, values, gamma)
                if q > best_value + theta:
                    best_action, best_value = action, q
            policy[state] = best_action
            if best_action != old_action:
                stable = False

        if stable:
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

values, policy = policy_iteration(mdp, gamma)

print("Optimal state values and policy:")
for state in mdp:
    print(state, "V =", round(values[state], 6),
          "Action =", policy.get(state, "Terminal"))
