import numpy as np


RI_VALUES = {
    1: 0.0,
    2: 0.0,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
}


def print_scale_hint():
    """
    Выводит подсказку по шкале Саати.
    """
    print("\nШкала Саати:")
    print("1  - равная важность")
    print("3  - умеренное превосходство")
    print("5  - существенное превосходство")
    print("7  - сильное превосходство")
    print("9  - очень сильное превосходство")
    print("2, 4, 6, 8 - промежуточные значения")
    print("Если второй объект важнее первого, вводите обратное значение.")
    print("Например: 1/3 = 0.3333, 1/5 = 0.2\n")


def input_matrix(items, matrix_name):
    """
    Ввод матрицы попарных сравнений для списка объектов.

    Args:
        items: Список названий объектов для сравнения.
        matrix_name: Название матрицы.

    Returns:
        matrix: Матрица попарных сравнений.
    """
    size = len(items)
    matrix = np.ones((size, size), dtype=float)

    print(f"\n=== Ввод матрицы: {matrix_name} ===")
    print("Сравнивайте первый объект со вторым.")
    print("Если первый важнее второго, введите число > 1.")
    print("Если первый менее важен, введите число < 1.\n")

    for i in range(size):
        for j in range(i + 1, size):
            prompt = (
                f"Насколько '{items[i]}' важнее/лучше, чем '{items[j]}'? "
            )
            value = float(input(prompt))
            matrix[i, j] = value
            matrix[j, i] = 1.0 / value

    return matrix


def calculate_weights(matrix):
    """
    Вычисляет вектор приоритетов и максимальное собственное значение.

    Args:
        matrix: Матрица попарных сравнений.

    Returns:
        weights: Нормированный вектор весов.
        lambda_max: Максимальное собственное значение.
    """
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    max_index = np.argmax(eigenvalues.real)

    weights = eigenvectors[:, max_index].real
    weights = weights / np.sum(weights)

    return weights, eigenvalues[max_index].real


def calculate_consistency(matrix, lambda_max):
    """
    Вычисляет индекс согласованности CI и отношение согласованности CR.

    Args:
        matrix: Матрица попарных сравнений.
        lambda_max: Максимальное собственное значение.

    Returns:
        ci: Индекс согласованности.
        cr: Отношение согласованности.
    """
    size = matrix.shape[0]
    ci = (lambda_max - size) / (size - 1)

    ri = RI_VALUES[size]
    cr = ci / ri if ri != 0 else 0.0

    return ci, cr


def print_weights(title, items, weights):
    """
    Красиво печатает веса.
    """
    print(f"\n{title}")
    for item, weight in zip(items, weights):
        print(f"{item:<18} {weight:.4f}")


def process_matrix(items, matrix_name):
    """
    Выполняет ввод матрицы, расчёт весов и проверку согласованности.

    Args:
        items: Список названий объектов.
        matrix_name: Название матрицы.

    Returns:
        weights: Вектор локальных весов.
        ci: Индекс согласованности.
        cr: Отношение согласованности.
    """
    while True:
        matrix = input_matrix(items, matrix_name)
        weights, lambda_max = calculate_weights(matrix)
        ci, cr = calculate_consistency(matrix, lambda_max)

        print(f"\nРезультаты для матрицы '{matrix_name}':")
        print(f"CI = {ci:.4f}")
        print(f"CR = {cr:.4f}")

        if cr <= 0.1:
            print("Матрица согласована.")
            return weights, ci, cr

        print("CR > 0.1. Суждения недостаточно согласованы.")
        print("Введите матрицу заново.\n")


def main():
    """
    Основная функция программы.
    """
    alternatives = [
        "PostgreSQL",
        "MongoDB",
        "Redis",
        "Cassandra",
        "MySQL",
        "DynamoDB",
    ]

    criteria = [
        "Производительность",
        "Стоимость",
        "Масштабируемость",
        "Поддержка",
    ]

    print("=== Метод анализа иерархий (AHP) ===")
    print("Цель: выбор лучшей СУБД для нового микросервиса")

    print("\nАльтернативы:")
    for item in alternatives:
        print(f"- {item}")

    print("\nКритерии:")
    for item in criteria:
        print(f"- {item}")

    print_scale_hint()

    criteria_weights, criteria_ci, criteria_cr = process_matrix(
        criteria,
        "Сравнение критериев",
    )

    print_weights(
        "Локальные веса критериев:",
        criteria,
        criteria_weights,
    )

    alternative_weights_by_criterion = []

    for criterion in criteria:
        weights, ci, cr = process_matrix(
            alternatives,
            f"Сравнение альтернатив по критерию '{criterion}'",
        )

        print_weights(
            f"Локальные веса альтернатив по критерию '{criterion}':",
            alternatives,
            weights,
        )

        alternative_weights_by_criterion.append(weights)

    alternative_weights_by_criterion = np.array(alternative_weights_by_criterion)

    global_weights = alternative_weights_by_criterion.T @ criteria_weights

    print_weights(
        "Глобальные веса альтернатив:",
        alternatives,
        global_weights,
    )

    best_index = np.argmax(global_weights)

    print("\nЛучшая альтернатива:")
    print(alternatives[best_index])


if __name__ == "__main__":
    main()
