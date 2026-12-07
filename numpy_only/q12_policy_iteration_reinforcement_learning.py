import numpy as np

def mdp_arrays(mdp):
    # P[a, s, s'] = transition probability, R[a, s] = expected immediate reward.
    states = list(mdp)
    actions = list(dict.fromkeys(a for acts in mdp.values() for a in acts))
    P = np.zeros((len(actions), len(states), len(states)))
    R = np.zeros((len(actions), len(states)))
    for s, acts in mdp.items():
        for a, transitions in acts.items():
            for probability, next_state, reward in transitions:
                P[actions.index(a), states.index(s), states.index(next_state)] += probability
                R[actions.index(a), states.index(s)] += probability*reward
    return states, actions, P, R


def policy_iteration(mdp, gamma=0.9, theta=1e-8):
    states, actions, P, R = mdp_arrays(mdp)
    n = len(states)
    policy = {s: next(iter(acts)) for s, acts in mdp.items() if acts}

    while True:
        # Evaluate the current policy exactly: V = (I - gamma*P_pi)^-1 R_pi.
        P_pi = np.zeros((n, n))
        R_pi = np.zeros(n)
        for s, a in policy.items():
            P_pi[states.index(s)] = P[actions.index(a), states.index(s)]
            R_pi[states.index(s)] = R[actions.index(a), states.index(s)]
        V = np.linalg.solve(np.eye(n) - gamma*P_pi, R_pi)
        Q = R + gamma*(P @ V)          # Q[a, s]

        # Improve the policy by choosing the best action in each state.
        stable = True
        for s in policy:
            old_action = policy[s]
            best_action = old_action
            best_value = Q[actions.index(old_action), states.index(s)]
            for a in mdp[s]:
                q = Q[actions.index(a), states.index(s)]
                if q > best_value + theta:
                    best_action, best_value = a, q
            policy[s] = best_action
            if best_action != old_action:
                stable = False

        if stable:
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

values, policy = policy_iteration(mdp, gamma)

print("Optimal state values and policy:")
for state in mdp:
    print(state, "V =", round(values[state], 6),
          "Action =", policy.get(state, "Terminal"))
