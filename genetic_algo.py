import random
from deap import base, creator, tools, algorithms
from train import evaluate_model

creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()

toolbox.register("lr", random.uniform, 0.0001, 0.01)
toolbox.register("neurons", random.randint, 32, 256)
toolbox.register("dropout", random.uniform, 0.1, 0.5)

toolbox.register("individual", tools.initCycle, creator.Individual,
                 (toolbox.lr, toolbox.neurons, toolbox.dropout), n=1)

toolbox.register("population", tools.initRepeat, list, toolbox.individual)

toolbox.register("evaluate", evaluate_model)
toolbox.register("mate", tools.cxBlend, alpha=0.5)
toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.2, indpb=0.2)
toolbox.register("select", tools.selTournament, tournsize=3)

def run_ga():

    population = toolbox.population(n=4)

    algorithms.eaSimple(population, toolbox,
                        cxpb=0.5,
                        mutpb=0.2,
                        ngen=2,
                        verbose=False)

    best = tools.selBest(population, k=1)[0]

    return best.fitness.values[0]
