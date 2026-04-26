import numpy as np
from scipy.optimize import linprog


def generate_security_model(n_nodes=6, seed=42):
    """
    Генерирует параметры модели безопасности для узлов сети.

    Args:
        n_nodes: Количество узлов сети.
        seed: Фиксированное зерно генератора случайных чисел.

    Returns:
        values: Ценности узлов.
        costs: Стоимости защиты узлов.
        p_succ_no_def: Вероятности успешной атаки без защиты.
        p_succ_def: Вероятности успешной атаки при защите.
        budget: Бюджет защитника.
    """
    rng = np.random.default_rng(seed)

    values = rng.integers(60, 181, size=n_nodes)
    costs = rng.integers(10, 41, size=n_nodes)

    p_succ_no_def = rng.uniform(0.65, 0.95, size=n_nodes)
    p_succ_def = rng.uniform(0.10, 0.45, size=n_nodes)

    # Гарантируем, что защита действительно снижает вероятность успеха
    p_succ_def = np.minimum(p_succ_def, p_succ_no_def - 0.05)
    p_succ_def = np.clip(p_succ_def, 0.05, 0.90)

    # Бюджет таков, чтобы нельзя было защитить все узлы полностью
    budget = 0.45 * np.sum(costs)

    return values, costs, p_succ_no_def, p_succ_def, budget


def solve_stackelberg_defense(
    values,
    costs,
    p_succ_no_def,
    p_succ_def,
    budget,
):
    """
    Решает задачу Штакельберга для защитника.

    Защитник выбирает вероятности защиты x_i.
    Атакующий после этого выбирает узел с максимальным ожидаемым ущербом.

    Минимизируется верхняя граница t на ожидаемый ущерб:
        U_i(x_i) <= t для всех i

    Args:
        values: Ценности узлов.
        costs: Стоимости защиты узлов.
        p_succ_no_def: Вероятности успеха атаки без защиты.
        p_succ_def: Вероятности успеха атаки при защите.
        budget: Бюджет защитника.

    Returns:
        defense_probs: Оптимальные вероятности защиты.
        game_value: Минимальный максимальный ожидаемый ущерб.
        expected_damages: Ожидаемые ущербы по узлам.
        attacked_node: Индекс узла, выбранного атакующим.
    """
    n_nodes = len(values)

    # d_i = насколько снижается ожидаемый ущерб при полной защите узла
    damage_reduction = values * (p_succ_no_def - p_succ_def)

    # base_damage_i = ожидаемый ущерб без защиты
    base_damage = values * p_succ_no_def

    # Переменные LP: x_1, ..., x_n, t
    # Цель: min t
    c = np.zeros(n_nodes + 1)
    c[-1] = 1.0

    # Ограничения вида:
    # base_damage_i - damage_reduction_i * x_i <= t
    # => -damage_reduction_i * x_i - t <= -base_damage_i
    a_ub = []
    b_ub = []

    for i in range(n_nodes):
        row = np.zeros(n_nodes + 1)
        row[i] = -damage_reduction[i]
        row[-1] = -1.0
        a_ub.append(row)
        b_ub.append(-base_damage[i])

    # Бюджет: sum(costs_i * x_i) <= budget
    budget_row = np.zeros(n_nodes + 1)
    budget_row[:n_nodes] = costs
    a_ub.append(budget_row)
    b_ub.append(budget)

    a_ub = np.array(a_ub)
    b_ub = np.array(b_ub)

    bounds = [(0.0, 1.0)] * n_nodes + [(0.0, None)]

    result = linprog(
        c,
        A_ub=a_ub,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
    )

    if not result.success:
        raise ValueError("Не удалось решить задачу Штакельберга.")

    defense_probs = result.x[:n_nodes]
    game_value = result.x[-1]

    expected_damages = values * (
        (1.0 - defense_probs) * p_succ_no_def
        + defense_probs * p_succ_def
    )

    attacked_node = int(np.argmax(expected_damages))

    return defense_probs, game_value, expected_damages, attacked_node


def print_model(values, costs, p_succ_no_def, p_succ_def, budget):
    """
    Печатает параметры модели.
    """
    print("Параметры модели безопасности:\n")
    print(
        f"{'Узел':<6}"
        f"{'V_i':<8}"
        f"{'C_i':<8}"
        f"{'P_no_def':<14}"
        f"{'P_def':<12}"
    )

    for i in range(len(values)):
        print(
            f"{i + 1:<6}"
            f"{values[i]:<8}"
            f"{costs[i]:<8}"
            f"{p_succ_no_def[i]:<14.4f}"
            f"{p_succ_def[i]:<12.4f}"
        )

    print(f"\nБюджет защитника B = {budget:.2f}\n")


def print_solution(
    values,
    costs,
    defense_probs,
    expected_damages,
    attacked_node,
    game_value,
):
    """
    Печатает найденное решение.
    """
    used_budget = np.sum(costs * defense_probs)

    print("Оптимальная стратегия защитника:\n")
    print(
        f"{'Узел':<6}"
        f"{'x_i':<12}"
        f"{'Ожидаемый ущерб':<20}"
    )

    for i in range(len(values)):
        print(
            f"{i + 1:<6}"
            f"{defense_probs[i]:<12.4f}"
            f"{expected_damages[i]:<20.4f}"
        )

    print(f"\nИспользованный бюджет: {used_budget:.4f}")
    print(f"Минимальный максимальный ущерб: {game_value:.4f}")
    print(f"Атакующий выберет узел: {attacked_node + 1}")
    print(
        f"Ожидаемый ущерб на выбранном узле: "
        f"{expected_damages[attacked_node]:.4f}"
    )


def main():
    """
    Основная функция программы.
    """
    seed = 42
    n_nodes = 6

    values, costs, p_succ_no_def, p_succ_def, budget = generate_security_model(
        n_nodes=n_nodes,
        seed=seed,
    )

    print_model(values, costs, p_succ_no_def, p_succ_def, budget)

    defense_probs, game_value, expected_damages, attacked_node = (
        solve_stackelberg_defense(
            values,
            costs,
            p_succ_no_def,
            p_succ_def,
            budget,
        )
    )

    print_solution(
        values,
        costs,
        defense_probs,
        expected_damages,
        attacked_node,
        game_value,
    )


if __name__ == "__main__":
    main()
