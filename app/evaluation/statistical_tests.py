"""
Statistical Test Suite Module for Aegis Quantum AI (Task 6.5 - Module 3).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Publication-Grade Statistical Validation Suite:
Provides statistical hypothesis testing & significance analysis:
- Paired t-test, Independent t-test
- Wilcoxon Signed-Rank Test, Mann-Whitney U Test
- One-Way ANOVA, Friedman Test
- McNemar Test, Chi-Square Test
- Pearson, Spearman, and Kendall Tau Correlations
- Shapiro-Wilk Normality Test

Calculates test statistics, exact p-values, effect sizes (Cohen's d, Rank Biserial, Eta-squared),
and hypothesis decisions ("reject_null" vs "fail_to_reject") for IEEE research verification.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
from dataclasses import dataclass, asdict
import numpy as np
from scipy import stats

from app.evaluation.evaluation_utils import result_serialization, safe_divide
from app.core.logging import logger


@dataclass
class StatisticalTestResult:
    """Dataclass storing complete output of a statistical significance test."""

    test_name: str
    statistic: float
    p_value: float
    effect_size: float
    effect_size_type: str
    decision: str  # 'reject_null' or 'fail_to_reject'
    alpha: float = 0.05
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Converts result to JSON-serializable dictionary."""
        return result_serialization(asdict(self))


class StatisticalTestSuite:
    """
    Comprehensive Statistical Test Suite for model comparison & significance analysis.
    """

    @classmethod
    def paired_t_test(
        cls,
        sample_a: Union[List[float], np.ndarray],
        sample_b: Union[List[float], np.ndarray],
        alpha: float = 0.05,
    ) -> StatisticalTestResult:
        """Executes Paired Student t-test and computes Cohen's d effect size."""
        a = np.array(sample_a, dtype=float)
        b = np.array(sample_b, dtype=float)
        res = stats.ttest_rel(a, b)

        # Cohen's d for paired samples
        diff = a - b
        sd = float(np.std(diff, ddof=1))
        d = safe_divide(float(np.mean(diff)), sd, default=0.0)

        p_val = float(res.pvalue)
        stat = float(res.statistic)
        decision = "reject_null" if p_val < alpha else "fail_to_reject"

        return StatisticalTestResult(
            test_name="Paired Student t-test",
            statistic=stat,
            p_value=p_val,
            effect_size=abs(d),
            effect_size_type="Cohen's d",
            decision=decision,
            alpha=alpha,
        )

    @classmethod
    def independent_t_test(
        cls,
        sample_a: Union[List[float], np.ndarray],
        sample_b: Union[List[float], np.ndarray],
        alpha: float = 0.05,
    ) -> StatisticalTestResult:
        """Executes Independent Two-Sample t-test."""
        a = np.array(sample_a, dtype=float)
        b = np.array(sample_b, dtype=float)
        res = stats.ttest_ind(a, b)

        # Pooled Cohen's d
        n1, n2 = len(a), len(b)
        s1, s2 = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
        s_pooled = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / max(1, n1 + n2 - 2))
        d = safe_divide(float(np.mean(a) - np.mean(b)), float(s_pooled), default=0.0)

        p_val = float(res.pvalue)
        stat = float(res.statistic)
        decision = "reject_null" if p_val < alpha else "fail_to_reject"

        return StatisticalTestResult(
            test_name="Independent Two-Sample t-test",
            statistic=stat,
            p_value=p_val,
            effect_size=abs(d),
            effect_size_type="Cohen's d",
            decision=decision,
            alpha=alpha,
        )

    @classmethod
    def wilcoxon_signed_rank_test(
        cls,
        sample_a: Union[List[float], np.ndarray],
        sample_b: Union[List[float], np.ndarray],
        alpha: float = 0.05,
    ) -> StatisticalTestResult:
        """Executes Wilcoxon Signed-Rank Test for non-parametric paired samples."""
        a = np.array(sample_a, dtype=float)
        b = np.array(sample_b, dtype=float)
        try:
            res = stats.wilcoxon(a, b)
            stat = float(res.statistic)
            p_val = float(res.pvalue)
        except Exception:
            stat, p_val = 0.0, 1.0

        # Rank-biserial correlation
        n = len(a)
        r = safe_divide(stat, (n * (n + 1)) / 2.0, default=0.0)
        decision = "reject_null" if p_val < alpha else "fail_to_reject"

        return StatisticalTestResult(
            test_name="Wilcoxon Signed-Rank Test",
            statistic=stat,
            p_value=p_val,
            effect_size=abs(r),
            effect_size_type="Rank-Biserial r",
            decision=decision,
            alpha=alpha,
        )

    @classmethod
    def mann_whitney_u_test(
        cls,
        sample_a: Union[List[float], np.ndarray],
        sample_b: Union[List[float], np.ndarray],
        alpha: float = 0.05,
    ) -> StatisticalTestResult:
        """Executes Mann-Whitney U Test for non-parametric independent samples."""
        a = np.array(sample_a, dtype=float)
        b = np.array(sample_b, dtype=float)
        res = stats.mannwhitneyu(a, b)

        n1, n2 = len(a), len(b)
        u_stat = float(res.statistic)
        p_val = float(res.pvalue)

        # Rank-biserial correlation for Mann-Whitney U
        r = 1.0 - (2.0 * u_stat) / max(1.0, n1 * n2)
        decision = "reject_null" if p_val < alpha else "fail_to_reject"

        return StatisticalTestResult(
            test_name="Mann-Whitney U Test",
            statistic=u_stat,
            p_value=p_val,
            effect_size=abs(r),
            effect_size_type="Rank-Biserial r",
            decision=decision,
            alpha=alpha,
        )

    @classmethod
    def anova_test(
        cls,
        *samples: Union[List[float], np.ndarray],
        alpha: float = 0.05,
    ) -> StatisticalTestResult:
        """Executes One-Way ANOVA across multiple sample distributions."""
        arrays = [np.array(s, dtype=float) for s in samples]
        res = stats.f_oneway(*arrays)

        stat = float(res.statistic)
        p_val = float(res.pvalue)

        # Eta-squared effect size
        all_data = np.concatenate(arrays)
        grand_mean = np.mean(all_data)
        ss_between = sum(len(arr) * (np.mean(arr) - grand_mean) ** 2 for arr in arrays)
        ss_total = sum((x - grand_mean) ** 2 for x in all_data)
        eta_sq = safe_divide(ss_between, ss_total, default=0.0)

        decision = "reject_null" if p_val < alpha else "fail_to_reject"

        return StatisticalTestResult(
            test_name="One-Way ANOVA",
            statistic=stat,
            p_value=p_val,
            effect_size=float(eta_sq),
            effect_size_type="Eta-squared",
            decision=decision,
            alpha=alpha,
        )

    @classmethod
    def friedman_test(
        cls,
        *samples: Union[List[float], np.ndarray],
        alpha: float = 0.05,
    ) -> StatisticalTestResult:
        """Executes Friedman Test for non-parametric repeated measures ANOVA."""
        arrays = [np.array(s, dtype=float) for s in samples]
        res = stats.friedmanchisquare(*arrays)

        stat = float(res.statistic)
        p_val = float(res.pvalue)

        # Kendall's W effect size
        k = len(arrays)
        n = len(arrays[0])
        w = safe_divide(stat, n * (k - 1), default=0.0)

        decision = "reject_null" if p_val < alpha else "fail_to_reject"

        return StatisticalTestResult(
            test_name="Friedman Test",
            statistic=stat,
            p_value=p_val,
            effect_size=float(w),
            effect_size_type="Kendall's W",
            decision=decision,
            alpha=alpha,
        )

    @classmethod
    def mcnemar_test(
        cls,
        preds_a: Union[List[int], np.ndarray],
        preds_b: Union[List[int], np.ndarray],
        targets: Union[List[int], np.ndarray],
        alpha: float = 0.05,
    ) -> StatisticalTestResult:
        """Executes McNemar Test on contingency table of paired prediction errors."""
        a_correct = (np.array(preds_a) == np.array(targets)).astype(int)
        b_correct = (np.array(preds_b) == np.array(targets)).astype(int)

        # Contingency counts
        b_no_a_yes = np.sum((a_correct == 1) & (b_correct == 0))
        a_no_b_yes = np.sum((a_correct == 0) & (b_correct == 1))

        # McNemar statistic with continuity correction
        stat = safe_divide((abs(b_no_a_yes - a_no_b_yes) - 1.0) ** 2, b_no_a_yes + a_no_b_yes, default=0.0)
        p_val = float(stats.chi2.sf(stat, df=1))

        decision = "reject_null" if p_val < alpha else "fail_to_reject"

        return StatisticalTestResult(
            test_name="McNemar Test",
            statistic=float(stat),
            p_value=p_val,
            effect_size=safe_divide(abs(b_no_a_yes - a_no_b_yes), b_no_a_yes + a_no_b_yes, default=0.0),
            effect_size_type="Discordance Ratio",
            decision=decision,
            alpha=alpha,
        )

    @classmethod
    def chi_square_test(
        cls,
        observed: np.ndarray,
        alpha: float = 0.05,
    ) -> StatisticalTestResult:
        """Executes Chi-Square Test of Independence for contingency tables."""
        res = stats.chi2_contingency(observed)
        stat = float(res.statistic)
        p_val = float(res.pvalue)

        # Cramer's V effect size
        n = np.sum(observed)
        min_dim = min(observed.shape) - 1
        cramers_v = np.sqrt(safe_divide(stat, n * max(1, min_dim), default=0.0))

        decision = "reject_null" if p_val < alpha else "fail_to_reject"

        return StatisticalTestResult(
            test_name="Chi-Square Test",
            statistic=stat,
            p_value=p_val,
            effect_size=float(cramers_v),
            effect_size_type="Cramer's V",
            decision=decision,
            alpha=alpha,
        )

    @classmethod
    def pearson_correlation(
        cls,
        sample_a: Union[List[float], np.ndarray],
        sample_b: Union[List[float], np.ndarray],
        alpha: float = 0.05,
    ) -> StatisticalTestResult:
        """Computes Pearson Linear Correlation coefficient and p-value."""
        res = stats.pearsonr(sample_a, sample_b)
        r = float(res.statistic)
        p_val = float(res.pvalue)

        decision = "reject_null" if p_val < alpha else "fail_to_reject"

        return StatisticalTestResult(
            test_name="Pearson Linear Correlation",
            statistic=r,
            p_value=p_val,
            effect_size=abs(r),
            effect_size_type="Pearson r",
            decision=decision,
            alpha=alpha,
        )

    @classmethod
    def spearman_correlation(
        cls,
        sample_a: Union[List[float], np.ndarray],
        sample_b: Union[List[float], np.ndarray],
        alpha: float = 0.05,
    ) -> StatisticalTestResult:
        """Computes Spearman Rank Correlation coefficient and p-value."""
        res = stats.spearmanr(sample_a, sample_b)
        rho = float(res.statistic)
        p_val = float(res.pvalue)

        decision = "reject_null" if p_val < alpha else "fail_to_reject"

        return StatisticalTestResult(
            test_name="Spearman Rank Correlation",
            statistic=rho,
            p_value=p_val,
            effect_size=abs(rho),
            effect_size_type="Spearman rho",
            decision=decision,
            alpha=alpha,
        )

    @classmethod
    def kendall_tau(
        cls,
        sample_a: Union[List[float], np.ndarray],
        sample_b: Union[List[float], np.ndarray],
        alpha: float = 0.05,
    ) -> StatisticalTestResult:
        """Computes Kendall Tau Rank Correlation coefficient and p-value."""
        res = stats.kendalltau(sample_a, sample_b)
        tau = float(res.statistic)
        p_val = float(res.pvalue)

        decision = "reject_null" if p_val < alpha else "fail_to_reject"

        return StatisticalTestResult(
            test_name="Kendall Tau Correlation",
            statistic=tau,
            p_value=p_val,
            effect_size=abs(tau),
            effect_size_type="Kendall tau",
            decision=decision,
            alpha=alpha,
        )

    @classmethod
    def shapiro_wilk_test(
        cls,
        sample: Union[List[float], np.ndarray],
        alpha: float = 0.05,
    ) -> StatisticalTestResult:
        """Executes Shapiro-Wilk Normality Test."""
        arr = np.array(sample, dtype=float)
        res = stats.shapiro(arr)

        stat = float(res.statistic)
        p_val = float(res.pvalue)
        decision = "reject_null" if p_val < alpha else "fail_to_reject"

        return StatisticalTestResult(
            test_name="Shapiro-Wilk Normality Test",
            statistic=stat,
            p_value=p_val,
            effect_size=stat,
            effect_size_type="W Statistic",
            decision=decision,
            alpha=alpha,
        )
