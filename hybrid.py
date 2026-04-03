from surrogate import SurrogateModel
from genetic_algo import toolbox
from train import evaluate_model
from deap import tools

def run_hybrid():

    surrogate = SurrogateModel()
    population = toolbox.population(n=4)

    # Step 1: Real evaluation
    for ind in population:
        acc = evaluate_model(ind)[0]
        ind.fitness.values = (acc,)
        surrogate.update(ind, acc)

    # Step 2: Train surrogate
    surrogate.train()

    # Step 3: Generate new candidates
    new_population = toolbox.population(n=4)

    # Step 4: Predict using surrogate
    for ind in new_population:
        pred = surrogate.predict(ind)
        ind.fitness.values = (pred,)

    # Step 5: Select best predicted
    best_pred = tools.selBest(new_population, k=1)[0]

    # Step 6: Real evaluation of best
    real_acc = evaluate_model(best_pred)[0]

    return real_acc
