import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gamma, beta
import seaborn as sns

# генерация выборки Z = X / (X + Y)
def generate_beta_sample(alpha1, alpha2, scale_beta, N):
    # scale_alpha - масштаб, N - кол-во итераций Монте-Карло (параметры формы И МАСШТАБА, НЕ СКОРОСТИ)
    if N <= 0:
        raise ValueError("Объем выборки N должен быть положительным.")
    if alpha1 <= 0 or alpha2 <= 0 or scale_beta <= 0:
        raise ValueError("Параметры alpha1, alpha2 и scale_beta должны быть положительными.")

    X = gamma.rvs(a=alpha1, scale=scale_beta, size=N)
    Y = gamma.rvs(a=alpha2, scale=scale_beta, size=N)

    Z = X / (X + Y)
    return Z

# наложение PDF на гистограмму
def plot_comparison(sample_Z, alpha1, alpha2, N, filename_prefix):
    # избегаем крайних 0 и 1 для pdf при альфа < 1
    eps = 1e-5
    x_values = np.linspace(eps, 1 - eps, 500)

    # pdf с выборкой, альфа, бета
    theoretical_pdf = beta.pdf(x_values, a=alpha1, b=alpha2)

    plt.figure(figsize=(10, 6))

    sns.histplot(sample_Z, bins=50, stat='density', color='skyblue',
                 label='Эмпирическое распределение (Монте-Карло)', alpha=0.7)

    plt.plot(x_values, theoretical_pdf, color='red', linestyle='--', linewidth=2,
             label=f'Теоретическая PDF Beta($\\alpha_1={alpha1}, \\alpha_2={alpha2}$)')

    plt.title(f'Сравнение эмпирического и теоретического Бета-распределений (N={N})')
    plt.xlabel('Значение Z = X / (X + Y)')
    plt.ylabel('Плотность')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()

    plt.savefig(f'{filename_prefix}_alpha1_{alpha1}_alpha2_{alpha2}_N{N}.png')
    plt.show()

from scipy.stats import kstest
# вычисление эмпирических и теоретических моментов для сравнения выборки с бета-распределением
# к-с тест
def calculate_metrics(sample_Z, alpha1, alpha2):
    # теоретическое и эмпирическое дисперсии и матожидания
    empirical_mean = np.mean(sample_Z)
    empirical_variance = np.var(sample_Z)

    theoretical_mean = alpha1 / (alpha1 + alpha2)
    theoretical_variance = (alpha1 * alpha2) / ((alpha1 + alpha2) ** 2 * (alpha1 + alpha2 + 1))

    # к-с: сравнение ecdf и cdf бета-распределения, гипотеза: выборка взята из теор. бета-распределения
    ks_statistic, p_value = kstest(sample_Z, lambda x: beta.cdf(x, a=alpha1, b=alpha2))
    # p > 0.05, гипотеза не отвергнута, p <= 0.05, гипотеза отвергается
    # чем меньше статистика, тем ближе edcf к cdf, и тем лучше выборка соответствует предполагаемому распределению
    metrics = {
        'empirical_mean': empirical_mean,
        'theoretical_mean': theoretical_mean,
        'empirical_variance': empirical_variance,
        'theoretical_variance': theoretical_variance,
        'ks_statistic': ks_statistic,
        'p_value': p_value
    }
    return metrics