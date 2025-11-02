import random
import matplotlib.pyplot as plt

class Agent:
    def __init__(self, name, strategy):
        self.name = name
        self.strategy = strategy
        self.score = 0
        self.last_move = None

    def decide(self, opponent_move):
        if self.strategy == 'cooperate':
            return 'C'
        if self.strategy == 'always_compete':
            return 'D'
        if self.strategy == 'random':
            return random.choice(['C', 'D'])
        if self.strategy == 'tit_for_tat':
            return 'C' if opponent_move is None else opponent_move


def get_scores(a, b):
    return {
        ('C', 'C'): (3, 3),
        ('D', 'C'): (5, 0),
        ('C', 'D'): (0, 5),
        ('D', 'D'): (1, 1)
    }[(a, b)]


def simulate(agent1, agent2, rounds=10):
    a1_scores, a2_scores = [], []
    for r in range(rounds):
        a1 = agent1.decide(agent2.last_move)
        a2 = agent2.decide(agent1.last_move)
        s1, s2 = get_scores(a1, a2)

        agent1.score += s1
        agent2.score += s2

        a1_scores.append(agent1.score)
        a2_scores.append(agent2.score)

        agent1.last_move, agent2.last_move = a1, a2

        print(f"Round {r+1}: {agent1.name}={a1}, {agent2.name}={a2} | Scores: {agent1.score}, {agent2.score}")

    return a1_scores, a2_scores


# Create agents and run game
alice = Agent("Alice", "tit_for_tat")
bob = Agent("Bob", "random")

a_scores, b_scores = simulate(alice, bob)

# Final result
print(f"\nFinal Scores: {alice.name}={alice.score}, {bob.name}={bob.score}")
print("Winner:", alice.name if alice.score > bob.score else bob.name if bob.score > alice.score else "Tie")

# Plot results
plt.plot(a_scores, label='Alice', marker='o')
plt.plot(b_scores, label='Bob', marker='x')
plt.xlabel("Round")
plt.ylabel("Score")
plt.title("Agent Score Over Time")
plt.legend()
plt.grid(True)
plt.show()

"""
An autonomous AI agent is a self-directed system that perceives its environment, makes decisions, and acts to achieve goals—often collaborating or competing in multi-agent systems (MAS). 
Such agents feature autonomy, perception, reasoning, and action. 
In simulations like a resource-gathering game, agents explore, collect, or share resources using rule-based logic. 
Key ideas include decision-making, environmental interaction, and cooperation vs. competition analysis, with results evaluated by performance, strategy effectiveness, and fairness.
"""