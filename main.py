import time
import matplotlib.pyplot as plt
from random_search import run_random_search
from genetic_algo import run_ga
from hybrid import run_hybrid

if __name__ == "__main__":

    start = time.time()
    rs_acc = run_random_search()
    rs_time = time.time() - start

    start = time.time()
    ga_acc = run_ga()
    ga_time = time.time() - start

    start = time.time()
    hybrid_acc = run_hybrid()
    hybrid_time = time.time() - start

    print("\nResults:")
    print("Random Search:", rs_acc, "Time:", rs_time)
    print("Genetic Algorithm:", ga_acc, "Time:", ga_time)
    print("Hybrid:", hybrid_acc, "Time:", hybrid_time)

    plt.bar(["Random", "GA", "Hybrid"],
            [rs_acc, ga_acc, hybrid_acc])
    plt.ylabel("Validation Accuracy")
    plt.title("Hyperparameter Optimization Comparison")
    plt.tight_layout()
    plt.show()
