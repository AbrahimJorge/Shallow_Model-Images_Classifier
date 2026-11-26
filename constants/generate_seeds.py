from random import choice, randint

def generate_seeds(seeds_number=1):
    seed_array = [randint(1, 1000) for _ in range(1000)]
    final_seeds = []

    for i in range(seeds_number):
        seed = choice(seed_array)

        final_seeds.append(seed)

    print(final_seeds)
    return final_seeds