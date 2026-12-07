import numpy as np

def mdp_arrays(mdp):
    # P[a, s, s'] = transition probability, R[a, s] = expected immediate reward.
    states = list(mdp)
    actions = list(dict.fromkeys(a for acts in mdp.values() for a in acts))
    P = np.zeros((len(actions), len(states), len(states)))
    R = np.zeros((len(actions), len(states)))
    allowed = np.zeros((len(actions), len(states)), dtype=bool)
    for s, acts in mdp.items():
        for a, transitions in acts.items():
            allowed[actions.index(a), states.index(s)] = True
            for probability, next_state, reward in transitions:
                P[actions.index(a), states.index(s), states.index(next_state)] += probability
                R[actions.index(a), states.index(s)] += probability*reward
    return states, actions, P, R, allowed


def value_iteration(mdp, gamma=0.9, theta=1e-8):
    states, actions, P, R, allowed = mdp_arrays(mdp)
    terminal = ~allowed.any(axis=0)
    V = np.zeros(len(states))

    # Bellman optimality updates until values converge.
    while True:
        Q = np.where(allowed, R + gamma*(P @ V), -np.inf)   # Q[a, s]
        new_V = np.where(terminal, 0.0, Q.max(axis=0))
        delta = np.abs(new_V - V).max()
        V = new_V
        if delta < theta:
            break

    # Extract the greedy policy using the converged values.
    Q = R + gamma*(P @ V)
    policy = {}
    for s, acts in mdp.items():
        if acts:
            policy[s] = max(acts, key=lambda a: Q[actions.index(a), states.index(s)])

    return {s: float(V[i]) for i, s in enumerate(states)}, policy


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
