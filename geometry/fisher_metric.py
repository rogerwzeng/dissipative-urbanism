"""
Fisher Information Metric for Demographic Statistical Manifold

This module implements the Fisher information metric calculation for urban demographic
data modeled as a 4-dimensional statistical manifold.

Mathematical Framework:
--------------------------
The statistical manifold M is parameterized by:
    θ¹: Population density
    θ²: Age distribution entropy  
    θ³: Income inequality (Gini coefficient)
    θ⁴: Racial/ethnic diversity (Shannon index)

The Fisher Information Metric is defined as:
    g_μν(θ) = E[∂_μ ℓ · ∂_ν ℓ]
    
where ℓ = log p(x; θ) is the log-likelihood of the probability distribution.

For multinomial demographic distributions, this induces a Riemannian metric
that measures the information distance between different demographic states.

References:
-----------
- Amari, S. (2016). Information Geometry and Its Applications. Springer.
- Nielsen, F. (2018). An Elementary Introduction to Information Geometry.
"""

import numpy as np
from scipy.stats import entropy
from scipy.spatial.distance import pdist, squareform
from typing import Dict, List, Tuple, Optional, Callable
import warnings


class FisherMetric:
    """
    Computes and manages the Fisher Information Metric for demographic data.
    
    Attributes:
        theta_names (list): Names of the demographic parameters
        dim (int): Dimension of the manifold (4)
        g_cache (dict): Cache for computed metrics
    """
    
    THETA_NAMES = ['population_density', 'age_entropy', 'income_gini', 'diversity_shannon']
    DIM = 4
    
    def __init__(self, regularization: float = 1e-6):
        """
        Initialize Fisher metric calculator.
        
        Args:
            regularization: Small constant to add to diagonal for numerical stability
        """
        self.regularization = regularization
        self.g_cache = {}
        
    def compute_fisher_metric(self, demographic_data: np.ndarray, 
                             method: str = 'empirical') -> np.ndarray:
        """
        Compute Fisher information metric g_μν from demographic distributions.
        
        The Fisher metric measures how much information the demographic data carries
        about the parameters. High metric values indicate directions where small 
        parameter changes lead to large distributional changes.
        
        Args:
            demographic_data: Array of shape (n_samples, 4) containing demographic
                             parameters [θ¹, θ², θ³, θ⁴] for multiple MSAs/years
            method: Method for computing Fisher metric:
                   - 'empirical': Empirical covariance-based estimate
                   - 'kernel': Kernel density estimation approach
                   - 'neural': Neural tangent kernel approximation
                   
        Returns:
            g: 4×4 Fisher information matrix (symmetric, positive semi-definite)
            
        Mathematical Formulation:
        -------------------------
        For empirical method:
            g_μν = Cov[∂_μ log p, ∂_ν log p] 
                 ≈ (1/N) Σᵢ (∂_μ log pᵢ)(∂_ν log pᵢ)
                 
        where pᵢ represents the probability weight for sample i.
        """
        demographic_data = np.asarray(demographic_data)
        
        if demographic_data.ndim == 1:
            demographic_data = demographic_data.reshape(1, -1)
            
        n_samples = demographic_data.shape[0]
        
        if method == 'empirical':
            return self._compute_empirical_fisher(demographic_data)
        elif method == 'kernel':
            return self._compute_kernel_fisher(demographic_data)
        elif method == 'hessian':
            return self._compute_hessian_fisher(demographic_data)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _compute_empirical_fisher(self, data: np.ndarray) -> np.ndarray:
        """
        Compute empirical Fisher information matrix.
        
        Uses the sample covariance of score functions (gradients of log-likelihood).
        For demographic data, we approximate scores via normalized deviations.
        """
        n_samples, n_params = data.shape
        
        if n_samples < 2:
            # Return identity for single sample
            return np.eye(n_params) * (1 + self.regularization)
        
        # Normalize data to create probability-like weights
        data_normalized = np.zeros_like(data)
        for i in range(n_params):
            col = data[:, i]
            min_val, max_val = np.min(col), np.max(col)
            if max_val > min_val:
                data_normalized[:, i] = (col - min_val) / (max_val - min_val)
            else:
                data_normalized[:, i] = 0.5  # Constant if no variation
        
        # Ensure positivity for log
        data_normalized = np.clip(data_normalized, 1e-10, 1.0)
        
        # Compute log-likelihood gradients (scores)
        # For multinomial-like model: ∂_μ log p ≈ (x_μ - E[x_μ]) / Var[x_μ]
        scores = np.zeros_like(data_normalized)
        for i in range(n_params):
            mean = np.mean(data_normalized[:, i])
            std = np.std(data_normalized[:, i])
            if std > 0:
                scores[:, i] = (data_normalized[:, i] - mean) / std
            else:
                scores[:, i] = 0.0
        
        # Fisher metric: g_μν = E[∂_μℓ ∂_νℓ] = (1/N) Σ scores_μ scores_ν
        fisher_matrix = (scores.T @ scores) / n_samples
        
        # Add regularization for positive definiteness
        fisher_matrix += self.regularization * np.eye(n_params)
        
        return fisher_matrix
    
    def _compute_kernel_fisher(self, data: np.ndarray, 
                              bandwidth: Optional[float] = None) -> np.ndarray:
        """
        Compute Fisher metric using kernel density estimation.
        
        This provides a smoother estimate of the information geometry by
        considering the local density structure of the data.
        """
        from scipy.spatial.distance import cdist
        
        n_samples, n_params = data.shape
        
        if n_samples < 2:
            return np.eye(n_params) * (1 + self.regularization)
        
        # Standardize data
        data_std = (data - np.mean(data, axis=0)) / (np.std(data, axis=0) + 1e-10)
        
        # Compute pairwise distances
        distances = cdist(data_std, data_std, 'euclidean')
        
        # Set bandwidth using Silverman's rule of thumb
        if bandwidth is None:
            bandwidth = 1.06 * np.std(data_std) * (n_samples ** (-1/5))
        
        # RBF kernel
        K = np.exp(-0.5 * (distances / bandwidth) ** 2)
        
        # Normalize to get probability weights
        p = K / np.sum(K, axis=1, keepdims=True)
        
        # Compute score functions (gradients of log kernel density)
        scores = np.zeros((n_samples, n_params))
        for i in range(n_samples):
            for mu in range(n_params):
                # Weighted gradient approximation
                diff = data_std[:, mu] - data_std[i, mu]
                scores[i, mu] = np.sum(p[i] * diff) / (bandwidth ** 2)
        
        # Fisher metric
        fisher_matrix = (scores.T @ scores) / n_samples
        fisher_matrix += self.regularization * np.eye(n_params)
        
        return fisher_matrix
    
    def _compute_hessian_fisher(self, data: np.ndarray) -> np.ndarray:
        """
        Compute Fisher metric via second-order approximation.
        
        Uses the relationship: g_μν = -E[∂_μ∂_ν log p]
        """
        n_samples, n_params = data.shape
        
        if n_samples < 4:
            return np.eye(n_params) * (1 + self.regularization)
        
        # Standardize
        data_mean = np.mean(data, axis=0)
        data_cov = np.cov(data.T)
        
        try:
            # For Gaussian: Fisher metric equals precision matrix
            precision = np.linalg.inv(data_cov + self.regularization * np.eye(n_params))
            return precision
        except np.linalg.LinAlgError:
            # Fallback to pseudo-inverse
            precision = np.linalg.pinv(data_cov + self.regularization * np.eye(n_params))
            return precision
    
    def compute_christoffel_symbols(self, g: np.ndarray, theta: np.ndarray,
                                   delta: float = 1e-4) -> np.ndarray:
        """
        Compute Christoffel symbols Γ^μ_νρ for geodesic equations.
        
        The Christoffel symbols appear in the geodesic equation:
            θ̈^μ + Γ^μ_νρ θ̇^ν θ̇^ρ = 0
            
        They are computed from derivatives of the metric:
            Γ^μ_νρ = (1/2) g^μσ (∂_ν g_ρσ + ∂_ρ g_νσ - ∂_σ g_νρ)
        
        Args:
            g: 4×4 Fisher metric matrix at point θ
            theta: Current point on manifold (4D parameter vector)
            delta: Finite difference step for numerical derivatives
            
        Returns:
            Gamma: 4×4×4 array of Christoffel symbols Γ^μ_νρ
        """
        dim = self.DIM
        
        # Inverse metric (with regularization)
        try:
            g_inv = np.linalg.inv(g)
        except np.linalg.LinAlgError:
            g_inv = np.linalg.pinv(g)
        
        # Compute metric derivatives numerically
        # We need ∂_ν g_ρσ at the current point
        dg = np.zeros((dim, dim, dim))
        
        for nu in range(dim):
            theta_plus = theta.copy()
            theta_minus = theta.copy()
            theta_plus[nu] += delta
            theta_minus[nu] -= delta
            
            # Compute metric at perturbed points
            g_plus = self.compute_fisher_metric(theta_plus.reshape(1, -1))
            g_minus = self.compute_fisher_metric(theta_minus.reshape(1, -1))
            
            # Central difference
            dg[nu] = (g_plus - g_minus) / (2 * delta)
        
        # Compute Christoffel symbols
        Gamma = np.zeros((dim, dim, dim))
        
        for mu in range(dim):
            for nu in range(dim):
                for rho in range(dim):
                    for sigma in range(dim):
                        Gamma[mu, nu, rho] += 0.5 * g_inv[mu, sigma] * (
                            dg[nu, rho, sigma] + dg[rho, nu, sigma] - dg[sigma, nu, rho]
                        )
        
        return Gamma
    
    def compute_sectional_curvature(self, g: np.ndarray, 
                                   tangent_plane: Optional[np.ndarray] = None) -> float:
        """
        Compute sectional curvature to detect manifold singularities (tearing).
        
        Sectional curvature measures how the manifold deviates from being flat.
        Diverging curvature indicates geometric singularities or "tearing" of
        the statistical manifold, corresponding to discontinuous demographic shifts.
        
        Args:
            g: 4×4 Fisher metric matrix
            tangent_plane: 2D array (2, 4) specifying tangent vectors for 
                          2D subspace. If None, uses first two basis vectors.
                          
        Returns:
            K: Sectional curvature (scalar)
            
        Mathematical Definition:
        -----------------------
        For orthonormal tangent vectors X, Y:
            K(X,Y) = R(X,Y,Y,X) / (|X|²|Y|² - ⟨X,Y⟩²)
            
        where R is the Riemann curvature tensor.
        
        Interpretation:
        --------------
        - K > 0: Sphere-like geometry (demographic convergence)
        - K < 0: Saddle-like geometry (demographic divergence)  
        - |K| → ∞: Singularity (manifold tearing)
        """
        dim = self.DIM
        
        # Default tangent plane
        if tangent_plane is None:
            tangent_plane = np.eye(dim)[:2]
        
        X, Y = tangent_plane[0], tangent_plane[1]
        
        # Compute Riemann tensor components (approximate)
        # For Fisher metric, we use the Amari-Chentsov tensor approximation
        R = self._compute_riemann_tensor(g)
        
        # Compute sectional curvature
        # K = R(X,Y,Y,X) / (g(X,X)g(Y,Y) - g(X,Y)²)
        
        R_xyyx = 0.0
        for i in range(dim):
            for j in range(dim):
                for k in range(dim):
                    for l in range(dim):
                        R_xyyx += X[i] * Y[j] * Y[k] * X[l] * R[i, j, k, l]
        
        g_xx = np.dot(X, g @ X)
        g_yy = np.dot(Y, g @ Y)
        g_xy = np.dot(X, g @ Y)
        
        denom = g_xx * g_yy - g_xy ** 2
        
        if abs(denom) < 1e-10:
            return 0.0  # Degenerate case
        
        K = R_xyyx / denom
        
        return K
    
    def _compute_riemann_tensor(self, g: np.ndarray, 
                               delta: float = 1e-4) -> np.ndarray:
        """
        Compute Riemann curvature tensor R^i_jkl numerically.
        
        Uses finite differences of Christoffel symbols:
            R^ρ_σμν = ∂_μ Γ^ρ_νσ - ∂_ν Γ^ρ_μσ + Γ^ρ_μλ Γ^λ_νσ - Γ^ρ_νλ Γ^λ_μσ
        """
        dim = self.DIM
        
        # Base point
        theta = np.zeros(dim)  # Local coordinates
        
        # Compute base Christoffel symbols
        Gamma_base = self.compute_christoffel_symbols(g, theta, delta)
        
        # Initialize Riemann tensor
        R = np.zeros((dim, dim, dim, dim))
        
        # Compute derivatives of Christoffel symbols
        for mu in range(dim):
            for nu in range(dim):
                theta_plus_mu = theta.copy()
                theta_plus_mu[mu] += delta
                Gamma_plus_mu = self.compute_christoffel_symbols(g, theta_plus_mu, delta)
                
                theta_plus_nu = theta.copy()
                theta_plus_nu[nu] += delta
                Gamma_plus_nu = self.compute_christoffel_symbols(g, theta_plus_nu, delta)
                
                for rho in range(dim):
                    for sigma in range(dim):
                        # ∂_μ Γ^ρ_νσ
                        dGamma_mu = (Gamma_plus_mu[rho, nu, sigma] - 
                                    Gamma_base[rho, nu, sigma]) / delta
                        
                        # ∂_ν Γ^ρ_μσ
                        dGamma_nu = (Gamma_plus_nu[rho, mu, sigma] - 
                                    Gamma_base[rho, mu, sigma]) / delta
                        
                        # Connection terms
                        conn_term = 0.0
                        for lam in range(dim):
                            conn_term += (Gamma_base[rho, mu, lam] * Gamma_base[lam, nu, sigma] -
                                         Gamma_base[rho, nu, lam] * Gamma_base[lam, mu, sigma])
                        
                        R[rho, sigma, mu, nu] = dGamma_mu - dGamma_nu + conn_term
        
        # Lower first index: R_ρσμν = g_ρα R^α_σμν
        R_lowered = np.einsum('ra,asmn->rsmn', g, R)
        
        return R_lowered
    
    def compute_ricci_curvature(self, g: np.ndarray) -> np.ndarray:
        """
        Compute Ricci curvature tensor R_μν = R^ρ_μρν.
        
        The Ricci curvature provides a measure of volume distortion in a given
        direction on the statistical manifold.
        """
        R_full = self._compute_riemann_tensor(g)
        # Contract first and third indices
        Ricci = np.einsum('rmrn->mn', R_full)
        return Ricci
    
    def compute_scalar_curvature(self, g: np.ndarray) -> float:
        """
        Compute scalar curvature R = g^μν R_μν.
        
        Scalar curvature provides a single number characterizing the overall
        geometry of the statistical manifold at a point.
        """
        try:
            g_inv = np.linalg.inv(g)
        except np.linalg.LinAlgError:
            g_inv = np.linalg.pinv(g)
        
        Ricci = self.compute_ricci_curvature(g)
        R_scalar = np.trace(g_inv @ Ricci)
        
        return R_scalar
    
    def compute_metric_eigenvalues(self, g: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute eigenvalues and eigenvectors of Fisher metric.
        
        The eigenvalues represent the "information scale" in each principal
direction. Small eigenvalues indicate directions of high uncertainty.
        
        Returns:
            eigenvalues: Sorted eigenvalues (descending)
            eigenvectors: Corresponding eigenvectors
        """
        eigenvalues, eigenvectors = np.linalg.eigh(g)
        
        # Sort in descending order
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        return eigenvalues, eigenvectors
    
    def condition_number(self, g: np.ndarray) -> float:
        """
        Compute condition number of Fisher metric.
        
        High condition number indicates ill-conditioned metric, potentially
        signaling approaching singularities.
        """
        eigenvalues = np.linalg.eigvalsh(g)
        
        # Filter out near-zero eigenvalues
        eigenvalues = eigenvalues[eigenvalues > 1e-10]
        
        if len(eigenvalues) == 0:
            return np.inf
        
        return np.max(eigenvalues) / np.min(eigenvalues)


def compute_fisher_metric(demographic_data: np.ndarray, 
                         method: str = 'empirical',
                         regularization: float = 1e-6) -> np.ndarray:
    """
    Convenience function to compute Fisher information metric.
    
    Args:
        demographic_data: Array of shape (n_samples, 4) with demographic params
        method: 'empirical', 'kernel', or 'hessian'
        regularization: Regularization parameter
        
    Returns:
        g: 4×4 Fisher information matrix
    """
    fisher = FisherMetric(regularization=regularization)
    return fisher.compute_fisher_metric(demographic_data, method=method)


def compute_christoffel_symbols(g: np.ndarray, theta: np.ndarray,
                               delta: float = 1e-4) -> np.ndarray:
    """
    Convenience function to compute Christoffel symbols.
    
    Args:
        g: 4×4 Fisher metric
        theta: Point on manifold
        delta: Finite difference step
        
    Returns:
        Gamma: 4×4×4 Christoffel symbols
    """
    fisher = FisherMetric()
    return fisher.compute_christoffel_symbols(g, theta, delta)


def compute_sectional_curvature(g: np.ndarray,
                               tangent_plane: Optional[np.ndarray] = None) -> float:
    """
    Convenience function to compute sectional curvature.
    
    Args:
        g: 4×4 Fisher metric
        tangent_plane: Optional 2D subspace specification
        
    Returns:
        K: Sectional curvature
    """
    fisher = FisherMetric()
    return fisher.compute_sectional_curvature(g, tangent_plane)


# Example usage and testing
if __name__ == "__main__":
    # Generate synthetic demographic data
    np.random.seed(42)
    n_samples = 100
    
    # Simulate demographic data for multiple MSAs
    data = np.column_stack([
        np.random.lognormal(8, 1, n_samples),      # population_density
        np.random.normal(3.5, 0.3, n_samples),     # age_entropy
        np.random.beta(2, 2, n_samples) * 0.2 + 0.35,  # income_gini
        np.random.exponential(0.5, n_samples)      # diversity_shannon
    ])
    
    # Compute Fisher metric
    fisher = FisherMetric()
    g = fisher.compute_fisher_metric(data, method='empirical')
    
    print("Fisher Information Metric:")
    print(g)
    print("\nEigenvalues:", fisher.compute_metric_eigenvalues(g)[0])
    print("\nCondition number:", fisher.condition_number(g))
    
    # Compute curvature at a point
    theta_point = np.mean(data, axis=0)
    K = fisher.compute_sectional_curvature(g)
    print(f"\nSectional curvature: {K:.6f}")
    
    # Compute Christoffel symbols
    Gamma = fisher.compute_christoffel_symbols(g, theta_point)
    print(f"\nChristoffel symbols shape: {Gamma.shape}")
    print(f"Sample Γ⁰₀₀ = {Gamma[0, 0, 0]:.6f}")
