import math
import matplotlib.pyplot as plt

def justify_choice(results, best_strategy):
    """
    Формирует текстовое обоснование выбора стратегии.
    """
    print("\nОБОСНОВАНИЕ ВЫБОРА СТРАТЕГИИ\n")

    for item in results:
        print(
            f"Стратегия '{item['strategy']}' "
            f"имеет EMV = {item['emv']:.2f} и sigma = {item['sigma']:.2f}."
        )

    print()
    print(
        "Выбор стратегии осуществляется на основе компромисса между "
        "ожидаемой доходностью (EMV) и риском (sigma)."
    )

    if best_strategy["strategy"] == "Тестирование":
        print(
            "Стратегия 'Тестирование' выбрана как наиболее сбалансированная: "
            "она обеспечивает достаточно высокий ожидаемый результат при "
            "умеренном уровне риска."
        )
    elif best_strategy["strategy"] == "Быстрый релиз":
        print(
            "Стратегия 'Быстрый релиз' выбрана, так как она даёт наибольший "
            "ожидаемый выигрыш, несмотря на повышенный риск."
        )
    else:
        print(
            "Стратегия 'Отмена' выбрана, так как она минимизирует риск, "
            "хотя и не приносит ожидаемой прибыли."
        )
def calculate_emv_and_sigma(strategy_data):
    """
    Вычисляет EMV и риск sigma для одной стратегии.

    strategy_data:
        словарь вида
        {
            "Состояние среды": {
                "prob": вероятность состояния,
                "results": {
                    "Результат": (вероятность результата, выплата)
                }
            }
        }
    """
    leaf_data = []
    emv = 0.0

    for state_name, state_info in strategy_data.items():
        state_prob = state_info["prob"]

        for result_name, result_info in state_info["results"].items():
            result_prob, payoff = result_info
            total_prob = state_prob * result_prob
            emv += total_prob * payoff

            leaf_data.append(
                {
                    "state": state_name,
                    "result": result_name,
                    "prob": total_prob,
                    "payoff": payoff,
                }
            )

    variance = 0.0
    for item in leaf_data:
        variance += item["prob"] * (item["payoff"] - emv) ** 2

    sigma = math.sqrt(variance)
    return emv, sigma, leaf_data


def draw_tree():
    """
    Рисует простую схему дерева решений.
    """
    plt.figure(figsize=(12, 7))
    ax = plt.gca()
    ax.axis("off")

    positions = {
        "root": (0.1, 0.5),

        "fast": (0.35, 0.8),
        "test": (0.35, 0.5),
        "cancel": (0.35, 0.2),

        "fast_s": (0.65, 0.9),
        "fast_p": (0.65, 0.8),
        "fast_f": (0.65, 0.7),

        "test_s": (0.65, 0.6),
        "test_p": (0.65, 0.5),
        "test_f": (0.65, 0.4),

        "cancel_s": (0.65, 0.3),
        "cancel_p": (0.65, 0.2),
        "cancel_f": (0.65, 0.1),
    }

    def node(name, text):
        x_pos, y_pos = positions[name]
        ax.text(
            x_pos,
            y_pos,
            text,
            ha="center",
            va="center",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black"),
        )

    def edge(start, end):
        x1, y1 = positions[start]
        x2, y2 = positions[end]
        ax.plot([x1, x2], [y1, y2], color="black")

    node("root", "Решение\nменеджера")

    node("fast", "Быстрый\nрелиз")
    node("test", "Тестирование")
    node("cancel", "Отмена")

    edge("root", "fast")
    edge("root", "test")
    edge("root", "cancel")

    node("fast_s", "Стабильная\nнагрузка")
    node("fast_p", "Пиковая\nнагрузка")
    node("fast_f", "Сбой\nзависимости")

    node("test_s", "Стабильная\nнагрузка")
    node("test_p", "Пиковая\nнагрузка")
    node("test_f", "Сбой\nзависимости")

    node("cancel_s", "Стабильная\nнагрузка")
    node("cancel_p", "Пиковая\nнагрузка")
    node("cancel_f", "Сбой\nзависимости")

    edge("fast", "fast_s")
    edge("fast", "fast_p")
    edge("fast", "fast_f")

    edge("test", "test_s")
    edge("test", "test_p")
    edge("test", "test_f")

    edge("cancel", "cancel_s")
    edge("cancel", "cancel_p")
    edge("cancel", "cancel_f")

    plt.title("Дерево решений для выбора стратегии релиза")
    plt.tight_layout()
    plt.savefig("task3_tree.png", dpi=200)
    plt.show()


def main():
    """
    Основная функция.
    """
    decision_tree = {
        "Быстрый релиз": {
            "Стабильная нагрузка": {
                "prob": 0.5,
                "results": {
                    "Успех": (0.7, 1800),
                    "Частичный успех": (0.2, 900),
                    "Провал": (0.1, -700),
                },
            },
            "Пиковая нагрузка": {
                "prob": 0.3,
                "results": {
                    "Успех": (0.35, 1300),
                    "Частичный успех": (0.3, 400),
                    "Провал": (0.35, -1400),
                },
            },
            "Сбой зависимости": {
                "prob": 0.2,
                "results": {
                    "Успех": (0.1, 600),
                    "Частичный успех": (0.2, -200),
                    "Провал": (0.7, -1800),
                },
            },
        },
        "Тестирование": {
            "Стабильная нагрузка": {
                "prob": 0.5,
                "results": {
                    "Успех": (0.8, 1500),
                    "Частичный успех": (0.15, 800),
                    "Провал": (0.05, -300),
                },
            },
            "Пиковая нагрузка": {
                "prob": 0.3,
                "results": {
                    "Успех": (0.6, 1100),
                    "Частичный успех": (0.25, 500),
                    "Провал": (0.15, -600),
                },
            },
            "Сбой зависимости": {
                "prob": 0.2,
                "results": {
                    "Успех": (0.25, 700),
                    "Частичный успех": (0.35, 100),
                    "Провал": (0.4, -900),
                },
            },
        },
        "Отмена": {
            "Стабильная нагрузка": {
                "prob": 0.5,
                "results": {
                    "Успех": (1.0, 0),
                    "Частичный успех": (0.0, 0),
                    "Провал": (0.0, 0),
                },
            },
            "Пиковая нагрузка": {
                "prob": 0.3,
                "results": {
                    "Успех": (1.0, 0),
                    "Частичный успех": (0.0, 0),
                    "Провал": (0.0, 0),
                },
            },
            "Сбой зависимости": {
                "prob": 0.2,
                "results": {
                    "Успех": (1.0, 0),
                    "Частичный успех": (0.0, 0),
                    "Провал": (0.0, 0),
                },
            },
        },
    }

    print("СТРУКТУРА ДЕРЕВА РЕШЕНИЙ\n")
    for strategy_name, strategy_data in decision_tree.items():
        print(f"Стратегия: {strategy_name}")
        for state_name, state_info in strategy_data.items():
            print(f"  Состояние среды: {state_name}, p = {state_info['prob']}")
            for result_name, result_info in state_info["results"].items():
                result_prob, payoff = result_info
                print(
                    f"    Результат: {result_name}, "
                    f"p = {result_prob}, "
                    f"выплата = {payoff}"
                )
        print()

    results = []

    for strategy_name, strategy_data in decision_tree.items():
        emv, sigma, leaf_data = calculate_emv_and_sigma(strategy_data)

        print(f"ПОДРОБНЫЕ РАСЧЁТЫ ДЛЯ СТРАТЕГИИ: {strategy_name}\n")
        print(
            f"{'Состояние среды':<22}"
            f"{'Результат':<18}"
            f"{'Итоговая вероятность':<22}"
            f"{'Выплата':<12}"
        )

        for item in leaf_data:
            print(
                f"{item['state']:<22}"
                f"{item['result']:<18}"
                f"{item['prob']:<22.4f}"
                f"{item['payoff']:<12.2f}"
            )

        print(f"\nEMV = {emv:.2f}")
        print(f"sigma = {sigma:.2f}")
        print("-" * 70)

        results.append(
            {
                "strategy": strategy_name,
                "emv": emv,
                "sigma": sigma,
            }
        )

    print("\nИТОГОВАЯ ТАБЛИЦА\n")
    print(f"{'Стратегия':<18}{'EMV':<15}{'sigma':<15}")

    for item in results:
        print(
            f"{item['strategy']:<18}"
            f"{item['emv']:<15.2f}"
            f"{item['sigma']:<15.2f}"
        )

    best_strategy = max(results, key=lambda item: item["emv"])
    

    print("\nОПТИМАЛЬНАЯ СТРАТЕГИЯ\n")
    print(f"Выбрана стратегия: {best_strategy['strategy']}")
    print(f"EMV = {best_strategy['emv']:.2f}")
    print(f"sigma = {best_strategy['sigma']:.2f}")

    justify_choice(results, best_strategy)

    draw_tree()


if __name__ == "__main__":
    main()
