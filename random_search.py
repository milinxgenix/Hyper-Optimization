import random
from train import evaluate_model

def run_random_search(n_trials=5):

    best_acc = 0

    for _ in range(n_trials):

        params = [
            random.uniform(0.0001, 0.01),
            random.randint(32, 256),
            random.uniform(0.1, 0.5)
        ]

        acc = evaluate_model(params)[0]


        if acc > best_acc:
            best_acc = acc

    return best_acc
