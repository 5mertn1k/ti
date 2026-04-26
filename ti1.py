import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog


def brown_robinson(payoff_matrix, iterations=5000, seed=42):
    """
    Реализует метод Брауна–Робинсона для матричной игры с нулевой суммой.

    Args:
        payoff_matrix: Платежная матрица игрока A.
        iterations: Число итераций метода.
        seed: Начальное значение генератора случайных чисел.

    Returns:
        p_strategy: Приближённая смешанная стратегия игрока A.
        q_strategy: Приближённая смешанная стратегия игрока B.
        game_value: Приближённая цена игры.
        lower_prices: Нижние оценки цены игры по итерациям.
        upper_prices: Верхние оценки цены игры по итерациям.
    """
    rng = np.random.default_rng(seed)
    n_rows, n_cols = payoff_matrix.shape

    row_counts = np.zeros(n_rows, dtype=int)
    col_counts = np.zeros(n_cols, dtype=int)

    row_payoffs = np.zeros(n_rows, dtype=float)
    col_payoffs = np.zeros(n_cols, dtype=float)

    lower_prices = np.zeros(iterations)
    upper_prices = np.zeros(iterations)

    current_row = rng.integers(0, n_rows)

    for step in range(1, iterations + 1):
        row_counts[current_row] += 1
        col_payoffs += payoff_matrix[current_row, :]

        current_col = np.argmin(col_payoffs)
        col_counts[current_col] += 1

        row_payoffs += payoff_matrix[:, current_col]
        current_row = np.argmax(row_payoffs)

        lower_prices[step - 1] = np.max(row_payoffs) / step
        upper_prices[step - 1] = np.min(col_payoffs) / step

    p_strategy = row_counts / iterations
    q_strategy = col_counts / iterations
    game_value = (lower_prices[-1] + upper_prices[-1]) / 2

    return p_strategy, q_strategy, game_value, lower_prices, upper_prices


def solve_game_lp(payoff_matrix):
    """
    Решает матричную игру через линейное программирование.

    Args:
        payoff_matrix: Платежная матрица игрока A.

    Returns:
        p_opt: Оптимальная смешанная стратегия игрока A.
        q_opt: Оптимальная смешанная стратегия игрока B.
        value_a: Цена игры из задачи игрока A.
        value_b: Цена игры из задачи игрока B.
    """
    n_rows, n_cols = payoff_matrix.shape

    c = np.concatenate([np.zeros(n_rows), [-1.0]])
    a_ub = np.hstack([-payoff_matrix.T, np.ones((n_cols, 1))])
    b_ub = np.zeros(n_cols)

    a_eq = np.zeros((1, n_rows + 1))
    a_eq[0, :n_rows] = 1
    b_eq = np.array([1.0])

    bounds_a = [(0, None)] * n_rows + [(None, None)]

    res_a = linprog(
        c,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=bounds_a,
        method="highs",
    )

    if not res_a.success:
        raise ValueError("Не удалось решить LP-задачу для игрока A.")

    p_opt = res_a.x[:n_rows]
    value_a = res_a.x[-1]

    c = np.concatenate([np.zeros(n_cols), [1.0]])
    a_ub = np.hstack([payoff_matrix, -np.ones((n_rows, 1))])
    b_ub = np.zeros(n_rows)

    a_eq = np.zeros((1, n_cols + 1))
    a_eq[0, :n_cols] = 1
    b_eq = np.array([1.0])

    bounds_b = [(0, None)] * n_cols + [(None, None)]

    res_b = linprog(
        c,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=bounds_b,
        method="highs",
    )

    if not res_b.success:
        raise ValueError("Не удалось решить LP-задачу для игрока B.")

    q_opt = res_b.x[:n_cols]
    value_b = res_b.x[-1]

    return p_opt, q_opt, value_a, value_b


def main():
    """Запускает генерацию матрицы, решение игры и визуализацию."""
    np.set_printoptions(precision=4, suppress=True)

    n_rows, n_cols = 12, 13
    seed = 42
    iterations = 5000

    rng = np.random.default_rng(seed)
    payoff_matrix = rng.integers(-100, 101, size=(n_rows, n_cols))

    print("Платёжная матрица:")
    print(payoff_matrix)
    print()

    p_br, q_br, value_br, lower_prices, upper_prices = brown_robinson(
        payoff_matrix,
        iterations=iterations,
        seed=seed,
    )

    print("=== Метод Брауна–Робинсона ===")
    print("Приближённая смешанная стратегия игрока A:")
    print(p_br)
    print()

    print("Приближённая смешанная стратегия игрока B:")
    print(q_br)
    print()

    print(f"Приближённая цена игры: {value_br:.6f}")
    print(f"Нижняя цена на последней итерации: {lower_prices[-1]:.6f}")
    print(f"Верхняя цена на последней итерации: {upper_prices[-1]:.6f}")
    print()

    p_lp, q_lp, value_a, value_b = solve_game_lp(payoff_matrix)

    print("=== Решение через линейное программирование ===")
    print("Оптимальная смешанная стратегия игрока A:")
    print(p_lp)
    print()

    print("Оптимальная смешанная стратегия игрока B:")
    print(q_lp)
    print()

    print(f"Цена игры по задаче игрока A: {value_a:.6f}")
    print(f"Цена игры по задаче игрока B: {value_b:.6f}")
    print()

    print("=== Сравнение ===")
    print(f"Разница |v_BR - v_LP| = {abs(value_br - value_a):.6f}")
    print()

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, iterations + 1), lower_prices, label="Нижняя цена игры")
    plt.plot(range(1, iterations + 1), upper_prices, label="Верхняя цена игры")
    plt.axhline(value_a, linestyle="--", label=f"Цена игры (LP) = {value_a:.4f}")
    plt.xlabel("Номер итерации")
    plt.ylabel("Цена игры")
    plt.title("Сходимость метода Брауна–Робинсона")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
