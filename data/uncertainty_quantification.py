"""
Uncertainty Quantification Module

Handles statistical uncertainty in Census/ACS data including:
- Census undercount uncertainty (2-5% range)
- Bayesian imputation for missing migration flows
- Error propagation for derived thermodynamic indicators
- Credible intervals for population estimates

Author: Dissipative Urbanism Research Team
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional, Callable
from scipy import stats
from scipy.special import expit, logit
import warnings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CensusUncertaintyQuantifier:
    """
    Handles uncertainty quantification for Census and ACS data.
    
    The Census Bureau acknowledges systematic undercounts ranging from
    2% (White population) to 5%+ (minority populations). This class
    provides methods to quantify and propagate this uncertainty.
    """
    
    # Census undercount rates by demographic group (from Census Bureau research)
    DEFAULT_UNDERCOUNT_RATES = {
        'overall': {'mean': 0.025, 'std': 0.008},      # 2.5% ± 0.8%
        'white': {'mean': 0.018, 'std': 0.005},        # 1.8% ± 0.5%
        'black': {'mean': 0.042, 'std': 0.012},        # 4.2% ± 1.2%
        'hispanic': {'mean': 0.048, 'std': 0.015},     # 4.8% ± 1.5%
        'asian': {'mean': 0.035, 'std': 0.010},        # 3.5% ± 1.0%
        'other': {'mean': 0.038, 'std': 0.011},        # 3.8% ± 1.1%
    }
    
    # ACS margin of error scaling factors (90% CI to 95% CI)
    ACS_MOE_SCALE = 1.645 / 1.28  # ≈ 1.285
    
    def __init__(
        self,
        undercount_rates: Optional[Dict] = None,
        confidence_level: float = 0.95
    ):
        """
        Initialize uncertainty quantifier.
        
        Args:
            undercount_rates: Custom undercount rates (defaults to Census estimates)
            confidence_level: Confidence level for intervals (default 95%)
        """
        self.undercount_rates = undercount_rates or self.DEFAULT_UNDERCOUNT_RATES
        self.confidence_level = confidence_level
        self.alpha = 1 - confidence_level
        self.z_score = stats.norm.ppf(1 - self.alpha / 2)
        
    def add_uncertainty_bounds(
        self,
        df: pd.DataFrame,
        value_col: str = 'population',
        undercount_group: str = 'overall',
        add_credible_intervals: bool = True
    ) -> pd.DataFrame:
        """
        Add uncertainty bounds to Census estimates.
        
        Adds:
        - {col}_lower: Lower bound of confidence interval
        - {col}_upper: Upper bound of confidence interval
        - {col}_uncertainty: Relative uncertainty measure
        
        Args:
            df: DataFrame with Census estimates
            value_col: Column containing estimates
            undercount_group: Demographic group for undercount rate
            add_credible_intervals: Whether to add Bayesian credible intervals
            
        Returns:
            DataFrame with uncertainty bounds added
        """
        result = df.copy()
        
        if value_col not in result.columns:
            logger.warning(f"Column {value_col} not found in DataFrame")
            return result
        
        # Get undercount parameters
        undercount = self.undercount_rates.get(
            undercount_group, 
            self.undercount_rates['overall']
        )
        
        rate_mean = undercount['mean']
        rate_std = undercount['std']
        
        # Calculate point estimate (observed) and true estimate
        observed = result[value_col].values
        
        # Adjust for undercount: true = observed / (1 - undercount_rate)
        # But we work with the uncertainty instead
        
        # Standard error of estimate
        se = observed * rate_std
        
        # Confidence intervals
        margin = self.z_score * se
        result[f'{value_col}_lower'] = np.maximum(0, observed - margin)
        result[f'{value_col}_upper'] = observed + margin
        
        # Relative uncertainty
        result[f'{value_col}_relative_uncertainty'] = se / (observed + 1)
        
        # Coefficient of variation
        result[f'{value_col}_cv'] = se / (observed + 1)
        
        if add_credible_intervals:
            # Add Bayesian credible intervals using MC sampling
            result = self._add_bayesian_credible_intervals(
                result, value_col, undercount
            )
        
        logger.info(f"Added uncertainty bounds for {value_col} "
                   f"({undercount_group}: {rate_mean*100:.1f}% ± {rate_std*100:.1f}%)")
        
        return result
    
    def _add_bayesian_credible_intervals(
        self,
        df: pd.DataFrame,
        value_col: str,
        undercount: Dict,
        n_samples: int = 1000
    ) -> pd.DataFrame:
        """
        Add Bayesian credible intervals using Monte Carlo sampling.
        
        Uses a hierarchical model:
        - True population ~ Gamma(observed, rate)
        - Undercount rate ~ Normal(mean, std)
        - Observed = True * (1 - undercount_rate)
        """
        result = df.copy()
        
        lower_ci = []
        upper_ci = []
        
        for _, row in df.iterrows():
            observed = row[value_col]
            
            if pd.isna(observed) or observed <= 0:
                lower_ci.append(np.nan)
                upper_ci.append(np.nan)
                continue
            
            # Monte Carlo sampling
            # Sample undercount rates
            rates = np.random.normal(
                undercount['mean'], 
                undercount['std'], 
                n_samples
            )
            rates = np.clip(rates, 0, 0.5)  # Clip to reasonable range
            
            # True population estimates
            true_pops = observed / (1 - rates)
            
            # Credible intervals
            lower = np.percentile(true_pops, (1 - self.confidence_level) / 2 * 100)
            upper = np.percentile(true_pops, (1 + self.confidence_level) / 2 * 100)
            
            lower_ci.append(lower)
            upper_ci.append(upper)
        
        result[f'{value_col}_cred_lower'] = lower_ci
        result[f'{value_col}_cred_upper'] = upper_ci
        
        return result
    
    def add_acs_margins_of_error(
        self,
        df: pd.DataFrame,
        estimate_col: str,
        moe_col: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Convert ACS margins of error to confidence intervals.
        
        ACS provides 90% confidence MOEs; this converts to 95% CI.
        
        Args:
            df: DataFrame with ACS estimates
            estimate_col: Column with point estimates
            moe_col: Column with MOE (if None, estimates from CV)
            
        Returns:
            DataFrame with 95% confidence intervals
        """
        result = df.copy()
        
        if moe_col and moe_col in result.columns:
            # Convert 90% MOE to 95% MOE
            moe_90 = result[moe_col]
            moe_95 = moe_90 * self.ACS_MOE_SCALE
        else:
            # Estimate MOE from coefficient of variation
            cv = 0.05  # Default 5% CV for ACS estimates
            moe_95 = result[estimate_col] * cv * self.z_score
        
        result[f'{estimate_col}_lower'] = result[estimate_col] - moe_95
        result[f'{estimate_col}_upper'] = result[estimate_col] + moe_95
        result[f'{estimate_col}_moe_95'] = moe_95
        
        return result
    
    def impute_missing_flows(
        self,
        flows_df: pd.DataFrame,
        msa_characteristics: Optional[pd.DataFrame] = None,
        method: str = 'bayesian',
        random_state: int = 42
    ) -> pd.DataFrame:
        """
        Impute unmeasured migration flows using Bayesian methods.
        
        Many county-to-county flows are unmeasured (suppressed) due to
        small sample sizes. This method uses Bayesian imputation to
        estimate these flows based on MSA characteristics and gravity model.
        
        Args:
            flows_df: DataFrame with observed flows
            msa_characteristics: DataFrame with MSA characteristics for modeling
            method: Imputation method ('bayesian', 'gravity', 'ensemble')
            random_state: Random seed for reproducibility
            
        Returns:
            DataFrame with imputed flows added
        """
        np.random.seed(random_state)
        
        result = flows_df.copy()
        
        # Identify unmeasured flows (zero or missing)
        if 'gross_migration' in result.columns:
            unmeasured_mask = (result['gross_migration'].isna()) | (result['gross_migration'] == 0)
        else:
            unmeasured_mask = result['flow_in'].isna() | result['flow_out'].isna()
        
        n_unmeasured = unmeasured_mask.sum()
        
        if n_unmeasured == 0:
            logger.info("No missing flows to impute")
            return result
        
        logger.info(f"Imputing {n_unmeasured} unmeasured flows using {method} method")
        
        if method == 'bayesian':
            result = self._bayesian_flow_imputation(result, msa_characteristics)
        elif method == 'gravity':
            result = self._gravity_model_imputation(result, msa_characteristics)
        elif method == 'ensemble':
            result = self._ensemble_imputation(result, msa_characteristics)
        else:
            raise ValueError(f"Unknown imputation method: {method}")
        
        # Mark imputed values
        result['flow_imputed'] = unmeasured_mask
        
        # Add imputation uncertainty
        if 'gross_migration' in result.columns:
            result['gross_migration_imputed_std'] = np.where(
                unmeasured_mask,
                result['gross_migration'] * 0.3,  # 30% uncertainty for imputed
                0
            )
        
        return result
    
    def _bayesian_flow_imputation(
        self,
        flows_df: pd.DataFrame,
        msa_characteristics: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Bayesian imputation using hierarchical Poisson-Gamma model.
        
        Model:
        - Flow ~ Poisson(lambda)
        - lambda ~ Gamma(alpha, beta)
        - alpha, beta informed by observed flows and MSA characteristics
        """
        result = flows_df.copy()
        
        # Use observed flows to estimate prior
        observed = result[result['gross_migration'] > 0]['gross_migration']
        
        if len(observed) == 0:
            logger.warning("No observed flows for Bayesian prior")
            return result
        
        # Estimate Gamma prior parameters from observed data
        mean_flow = observed.mean()
        var_flow = observed.var()
        
        if var_flow > 0:
            # Method of moments for Gamma
            alpha_prior = mean_flow**2 / var_flow
            beta_prior = mean_flow / var_flow
        else:
            alpha_prior = 1.0
            beta_prior = 1.0 / max(mean_flow, 1)
        
        # Identify missing flows
        missing_mask = (result['gross_migration'].isna()) | (result['gross_migration'] == 0)
        
        # Impute using posterior predictive
        # For simplicity, use posterior mean: (alpha + n) / (beta + 1)
        # where n=0 for unobserved
        imputed_values = stats.gamma.rvs(
            alpha_prior,
            scale=1/beta_prior,
            size=missing_mask.sum()
        )
        
        # Scale imputations by MSA size if characteristics available
        if msa_characteristics is not None:
            imputed_values = self._scale_by_msa_size(
                result[missing_mask], 
                imputed_values, 
                msa_characteristics
            )
        
        result.loc[missing_mask, 'gross_migration'] = np.maximum(1, imputed_values)
        result.loc[missing_mask, 'flow_in'] = np.maximum(1, imputed_values / 2)
        result.loc[missing_mask, 'flow_out'] = np.maximum(1, imputed_values / 2)
        result.loc[missing_mask, 'net_migration'] = 0  # Assume balanced
        
        return result
    
    def _gravity_model_imputation(
        self,
        flows_df: pd.DataFrame,
        msa_characteristics: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Gravity model imputation for migration flows.
        
        Gravity model: Flow_ij = k * (Pop_i^alpha * Pop_j^beta) / Distance_ij^gamma
        """
        result = flows_df.copy()
        
        # If no characteristics provided, use simple mean imputation
        if msa_characteristics is None:
            mean_flow = result[result['gross_migration'] > 0]['gross_migration'].mean()
            missing_mask = (result['gross_migration'].isna()) | (result['gross_migration'] == 0)
            result.loc[missing_mask, 'gross_migration'] = max(1, mean_flow * 0.1)
            return result
        
        # Fit gravity model parameters from observed data
        # Simplified: use population product as predictor
        result = result.merge(
            msa_characteristics[['msa_code', 'population']].rename(
                columns={'population': 'origin_pop', 'msa_code': 'origin_msa'}
            ),
            on='origin_msa',
            how='left'
        )
        result = result.merge(
            msa_characteristics[['msa_code', 'population']].rename(
                columns={'population': 'dest_pop', 'msa_code': 'dest_msa'}
            ),
            on='dest_msa',
            how='left'
        )
        
        # Calculate gravity predictor
        result['gravity_predictor'] = np.sqrt(result['origin_pop'] * result['dest_pop'])
        
        # Fit model on observed data
        observed = result[result['gross_migration'] > 0]
        if len(observed) > 0:
            # Simple log-linear regression
            log_flow = np.log(observed['gross_migration'] + 1)
            log_gravity = np.log(observed['gravity_predictor'] + 1)
            
            # Estimate coefficient
            slope = np.cov(log_flow, log_gravity)[0, 1] / np.var(log_gravity)
            intercept = log_flow.mean() - slope * log_gravity.mean()
            
            # Predict missing values
            missing_mask = (result['gross_migration'].isna()) | (result['gross_migration'] == 0)
            log_pred = intercept + slope * np.log(result.loc[missing_mask, 'gravity_predictor'] + 1)
            pred = np.exp(log_pred) - 1
            
            result.loc[missing_mask, 'gross_migration'] = np.maximum(1, pred)
            result.loc[missing_mask, 'flow_in'] = np.maximum(1, pred / 2)
            result.loc[missing_mask, 'flow_out'] = np.maximum(1, pred / 2)
            result.loc[missing_mask, 'net_migration'] = 0
        
        # Clean up temporary columns
        result = result.drop(columns=['origin_pop', 'dest_pop', 'gravity_predictor'], errors='ignore')
        
        return result
    
    def _ensemble_imputation(
        self,
        flows_df: pd.DataFrame,
        msa_characteristics: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Ensemble imputation combining multiple methods.
        
        Uses weighted average of Bayesian and gravity model predictions.
        """
        # Get predictions from each method
        bayesian_result = self._bayesian_flow_imputation(flows_df.copy(), msa_characteristics)
        gravity_result = self._gravity_model_imputation(flows_df.copy(), msa_characteristics)
        
        # Ensemble average
        result = flows_df.copy()
        missing_mask = (result['gross_migration'].isna()) | (result['gross_migration'] == 0)
        
        result.loc[missing_mask, 'gross_migration'] = (
            bayesian_result.loc[missing_mask, 'gross_migration'] * 0.5 +
            gravity_result.loc[missing_mask, 'gross_migration'] * 0.5
        )
        
        result.loc[missing_mask, 'flow_in'] = result.loc[missing_mask, 'gross_migration'] / 2
        result.loc[missing_mask, 'flow_out'] = result.loc[missing_mask, 'gross_migration'] / 2
        result.loc[missing_mask, 'net_migration'] = 0
        
        return result
    
    def _scale_by_msa_size(
        self,
        missing_flows: pd.DataFrame,
        imputed_values: np.ndarray,
        msa_characteristics: pd.DataFrame
    ) -> np.ndarray:
        """Scale imputed flows by MSA size characteristics."""
        # Merge MSA characteristics
        merged = missing_flows.merge(
            msa_characteristics[['msa_code', 'population']].rename(
                columns={'msa_code': 'origin_msa', 'population': 'origin_pop'}
            ),
            on='origin_msa',
            how='left'
        )
        merged = merged.merge(
            msa_characteristics[['msa_code', 'population']].rename(
                columns={'msa_code': 'dest_msa', 'population': 'dest_pop'}
            ),
            on='dest_msa',
            how='left'
        )
        
        # Scale by geometric mean of populations
        pop_scale = np.sqrt(merged['origin_pop'].fillna(100000) * merged['dest_pop'].fillna(100000))
        pop_scale = pop_scale / pop_scale.mean()  # Normalize
        
        return imputed_values * pop_scale.values
    
    def propagate_uncertainty(
        self,
        df: pd.DataFrame,
        input_cols: List[str],
        derived_col: str,
        derivation_func: Callable,
        n_samples: int = 1000
    ) -> pd.DataFrame:
        """
        Propagate uncertainty through derived calculations.
        
        Uses Monte Carlo simulation to propagate input uncertainties
        through arbitrary functions.
        
        Args:
            df: DataFrame with input columns and uncertainty bounds
            input_cols: Columns used in derivation
            derived_col: Name for derived column
            derivation_func: Function that computes derived value
            n_samples: Number of MC samples
            
        Returns:
            DataFrame with derived column and uncertainty bounds
        """
        result = df.copy()
        
        derived_values = []
        derived_lowers = []
        derived_uppers = []
        
        for _, row in df.iterrows():
            # Sample from input distributions
            samples = {}
            for col in input_cols:
                mean = row.get(col, 0)
                std_col = f'{col}_relative_uncertainty'
                std = row.get(std_col, 0.05) * abs(mean) if std_col in row else mean * 0.05
                
                if pd.isna(mean):
                    samples[col] = np.full(n_samples, np.nan)
                else:
                    samples[col] = np.random.normal(mean, std, n_samples)
            
            # Apply derivation function
            try:
                derived_samples = derivation_func(**samples)
                derived_values.append(np.median(derived_samples))
                derived_lowers.append(np.percentile(derived_samples, 2.5))
                derived_uppers.append(np.percentile(derived_samples, 97.5))
            except Exception as e:
                logger.warning(f"Error in uncertainty propagation: {e}")
                derived_values.append(np.nan)
                derived_lowers.append(np.nan)
                derived_uppers.append(np.nan)
        
        result[derived_col] = derived_values
        result[f'{derived_col}_lower'] = derived_lowers
        result[f'{derived_col}_upper'] = derived_uppers
        
        return result
    
    def calculate_coverage_statistics(
        self,
        df: pd.DataFrame,
        value_col: str,
        lower_col: str,
        upper_col: str,
        true_values: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Calculate coverage statistics for uncertainty intervals.
        
        Args:
            df: DataFrame with intervals
            value_col: Point estimate column
            lower_col: Lower bound column
            upper_col: Upper bound column
            true_values: Optional true values for validation
            
        Returns:
            Dictionary of coverage statistics
        """
        stats_dict = {
            'n_observations': len(df),
            'interval_width_mean': (df[upper_col] - df[lower_col]).mean(),
            'interval_width_median': (df[upper_col] - df[lower_col]).median(),
            'relative_width_mean': ((df[upper_col] - df[lower_col]) / (df[value_col] + 1)).mean(),
        }
        
        if true_values is not None:
            coverage = ((true_values >= df[lower_col]) & (true_values <= df[upper_col])).mean()
            stats_dict['empirical_coverage'] = coverage
            stats_dict['expected_coverage'] = self.confidence_level
            stats_dict['coverage_error'] = coverage - self.confidence_level
        
        return stats_dict


# Convenience functions
def add_uncertainty_bounds(
    df: pd.DataFrame,
    value_col: str = 'population',
    undercount_group: str = 'overall',
    confidence_level: float = 0.95
) -> pd.DataFrame:
    """Add uncertainty bounds (convenience function)."""
    quantifier = CensusUncertaintyQuantifier(confidence_level=confidence_level)
    return quantifier.add_uncertainty_bounds(df, value_col, undercount_group)


def impute_missing_flows(
    flows_df: pd.DataFrame,
    msa_characteristics: Optional[pd.DataFrame] = None,
    method: str = 'bayesian'
) -> pd.DataFrame:
    """Impute missing flows (convenience function)."""
    quantifier = CensusUncertaintyQuantifier()
    return quantifier.impute_missing_flows(flows_df, msa_characteristics, method)


def add_acs_margins_of_error(
    df: pd.DataFrame,
    estimate_col: str,
    moe_col: Optional[str] = None
) -> pd.DataFrame:
    """Add ACS margins of error (convenience function)."""
    quantifier = CensusUncertaintyQuantifier()
    return quantifier.add_acs_margins_of_error(df, estimate_col, moe_col)


if __name__ == '__main__':
    # Test the uncertainty quantification
    logging.basicConfig(level=logging.INFO)
    
    print("Testing Uncertainty Quantification Module...")
    
    quantifier = CensusUncertaintyQuantifier()
    
    # Test uncertainty bounds
    test_data = pd.DataFrame({
        'msa_code': ['10140', '10180', '10420'],
        'msa_name': ['Test MSA 1', 'Test MSA 2', 'Test MSA 3'],
        'population': [100000, 500000, 1000000],
        'year': [2020, 2020, 2020]
    })
    
    result = quantifier.add_uncertainty_bounds(test_data, 'population')
    print("\nUncertainty bounds added:")
    print(result[['msa_code', 'population', 'population_lower', 'population_upper']])
    
    # Test flow imputation
    test_flows = pd.DataFrame({
        'origin_msa': ['10140', '10140', '10180', '10180'],
        'dest_msa': ['10180', '10420', '10140', '10420'],
        'flow_in': [100, 0, 80, 200],
        'flow_out': [80, 0, 100, 150],
        'gross_migration': [180, 0, 180, 350],
        'year': [2020, 2020, 2020, 2020]
    })
    
    imputed = quantifier.impute_missing_flows(test_flows)
    print("\nImputed flows:")
    print(imputed[['origin_msa', 'dest_msa', 'gross_migration', 'flow_imputed']])
