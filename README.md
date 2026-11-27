# Python code

Run the code to initiate virtual python environment and install dependencies:

```shell
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Jupyther notebooks are used to demonstrate Wigner function for spin systems:

- `draw_2d_wigner.ipynb`/`draw_3d_wigner.ipynb` – Plot Wigner function in 2D or 3D for a given state `rho` of a qudit with dimension `dim`.
- `expr_wigner.ipynb` – Print mathematical expressions for Wigner transformation of a qudit with dimension `dim`.
- `collect_wigner_cache.py [limit]` – Evaluate expressions for many `dim` values and stores in cache file `wigner/.cache/Su2Group.pkl`. Optionaly, you can pass integer value and the process will stop, when all `dim <= limit` are evaluated. Otherwise, process will run indefinitely.

`dim` value could be set to any integer ≥2.

# Wigner transformation for $SU(2)$ group

Implementation is based on papers [Champion, Wang, Parker, & Blok](https://journals.aps.org/prx/abstract/10.1103/vbh4-lysv) and [Brif & Mann](https://journals.aps.org/pra/abstract/10.1103/PhysRevA.59.971).


## $SU(2)$ group

$SU(2)$ is a Lie group with the following Lie algebra:

$$
\{\hat{J}_x, \hat{J}_y, \hat{J}_z\}
$$

$$
\left[\hat{J}_a, \hat{J}_b\right] = \iota \varepsilon_{abc}~\hat{J}_c
$$

Such group has infinite amount of unitary irreducible representations that are distinguished by index $j$.
Their Hilbert space $\mathcal{H}_j$ is spanned by the orthonormal basis $|j, j{-}n\rangle$, where $n = 0,1,2,\dots,2j$. Thus, it can be used to represent qudit with dimension $d=2j{+}1$.

Phase space is described with spherical angles $\theta$ and $\phi$.
In this document point on the sphere with $(\theta, \phi)$ is also denoted as $\Omega$.
And the displacement in phase space has the form:

$$
\hat{D}(\Omega) = \hat{D}(\theta, \phi) = e^{-\iota \phi \hat{J}_z} ~ e^{-\iota \theta \hat{J}_y}
$$


## Wigner transform for spin systems
Wigner transform of the density matrix is called the Wigner function.
It is defined as following:

$$
W_{\hat{\rho}}(\Omega) = \operatorname{Tr}\left( \hat{\rho} ~ \hat{\Delta}(\Omega)  \right)
$$

Here:

$$
\hat{\Delta}(\Omega) = \hat{D}(\Omega) \hat{M} \hat{D}^\dagger(\Omega)
$$

is the Stratonovich-Weyl kernel and $\hat{M}$ - finite dimensional analogue of Parity operator:

$$
\hat{M} = \sum_{n=0}^{2j+1} \sum_{l=0}^{2j} \frac {2l + 1} {2j + 1} ~ C_{j,j-n;l,0}^{j,j{-}n} ~ \ket{j,j{-}n} \bra{j,j{-}n}
$$

$$
\operatorname{Tr}\left( \hat{M} \right) = 1 \qquad \operatorname{Tr}\left( \hat{M}^2 \right) = 2j{+}1 = d
$$

### Wigner transform integral:

$$
\int_{X} d\mu(\Omega) W_{\hat{A}}(\Omega) = \operatorname{Tr}\left( \hat{A} \right) \qquad d\mu(\Omega) = \frac{2j{+}1}{4\pi} ~ \sin\theta d\theta ~ d\phi
$$

### Upper bound for Wigner transform
$$
\Big| W_{\hat{A}}(\Omega) \Big|^2 = \left| \operatorname{Tr}\left( \hat{A} ~ \hat{\Delta}(\Omega) \right) \right|^2 \le \operatorname{Tr}\left( \hat{A}^2 \right) ~ \operatorname{Tr}\left( \hat{\Delta}(\Omega)^2 \right) = \operatorname{Tr}\left( \hat{A}^2 \right) ~ \operatorname{Tr}\left( \hat{M}^2 \right) = \operatorname{Tr}\left( \hat{A}^2 \right) ~ (2j{+}1)
$$

$$
\Big| W_{\hat{A}}(\Omega) \Big| \le \sqrt{ \operatorname{Tr}\left( \hat{A}^2 \right) ~ (2j{+}1) }
$$

$$
\Big| W_{\hat{\rho}}(\Omega) \Big| \le \sqrt{ 2j{+}1 }
$$

### Backward Wigner transform
$$
\hat{A} = \int_{X} d\mu(\Omega) W_{\hat{A}}(\Omega) ~ \hat{\Delta}(\Omega)
$$

## Wigner tomography

### Longtitudial angle $\phi$ tomography:

$$
W(\theta, \phi)
= \operatorname{Tr} \left( \cdots e^{-\iota \phi \hat{J}_z} \cdots e^{\iota \phi \hat{J}_z} \cdots \right) \\
= \sum_{m_0,m_1=-j}^{+j} W_{m_0,m_1}(\theta) ~ e^{\iota (m_0-m_1) \phi}
= \sum_{\mu=-2j}^{+2j} W_\mu(\theta) ~ e^{\iota \mu \phi}
$$

$$
\sum_{m=-2j}^{+2j} e^{\iota \mu \phi_m} e^{-\iota \mu' \phi_m}
= \delta_{\mu,\mu'}
\quad
\phi_m = \phi_0 + \frac{2\pi}{4j{+}1}m
$$

$$
W_\mu(\theta) = \frac{1}{4j{+}1} \sum_{m=-2j}^{+2j} W(\theta, \phi_m) e^{-\iota \mu \phi_m}
\qquad
W_{-\mu}(\theta) = W_\mu^*(\theta)
$$

Hence the integration trick emerges:

$$
\frac{1}{2\pi} \int_0^{2\pi} W(\theta, \phi) ~ d\phi
= \frac{1}{4j{+}1} \sum_{m=-j}^{+j} W (\theta, \phi_m)
$$

### Latitudial anlge $\theta$ tomography:

$$
W(\theta, \phi)
= \operatorname{Tr} \left( \cdots e^{-\iota \theta \hat{J}_y} \cdots e^{\iota \theta \hat{J}_y} \cdots \right) \\
= \sum_{l_0,l_1=-j}^{+j} W_{l_0,l_1}(\phi) ~ e^{\iota (l_0-l_1) \theta}
= \sum_{\lambda=-2j}^{+2j} W_\lambda(\phi) ~ e^{\iota \lambda \theta}
$$

$$
W(-\theta, \phi)
= \sum_{\lambda=-2j}^{+2j} W_\lambda(\phi) ~ e^{-\iota \lambda \theta}
= \sum_{\lambda=-2j}^{+2j} W_\lambda(\phi)^* ~ e^{\iota \lambda \theta}
$$

$$
\theta_l = \frac{\pi}{4j{+}1} l
$$

$$
W_\lambda(\phi)
= \frac{1}{4j{+}1} \sum_{l=-2j}^{+2j} W(\theta_l, \phi) e^{-\iota \lambda \theta_l}
$$
With real discrete Fourier transform:
$$
W_\lambda(\phi)
= \frac{1}{4j{+}1} W(0, \phi)
+ \frac{1}{4j{+}1} \sum_{l=1}^{+2j} \left( W(\theta_l, \phi) + W(-\theta_l, \phi) \right)
\cos(\lambda \theta_l)
\\
W(-\theta, \phi) = W(\theta, \phi \pm \pi)
\\
W_{-\lambda}(\phi) = W_\lambda^*(\phi)
$$

Hence the integration trick emerges:

$$
\frac{1}{\pi} \int_0^{\pi} W(\theta, \phi) ~ \sin\theta d\theta
= \frac{1}{4j{+}1} \sum_{l=-2j}^{+2j} W(\theta_l, \phi) ~ K_{\lfloor j \rfloor}(\theta_l)
$$

$$
K_n(\tilde{\theta})
= \frac{2}{\pi}\sum_{\lambda=-n}^{+n} \frac{e^{-\iota 2\lambda \tilde{\theta}}}{1-4\lambda^2}
= \frac{2}{\pi} + \frac{4}{\pi}\sum_{\lambda=1}^{+n} \frac{\cos(2\lambda ~ \tilde{\theta})}{1-4\lambda^2}
$$

$$
\lim_{n\to\infty} K_n(\tilde{\theta}) = \left| \sin\tilde{\theta} \right|
$$

### Spherical tomography

Wigner function's decomposition into spherical harmonics:
$$
W(\theta, \phi) = \sum_{l=0}^{2j} \sum_{m=-l}^{+l} W_{l,m} Y_{l,m}(\theta, \phi)
$$

$$
W_{l,m} = \int_{0}^{2\pi}\int_{0}^{\pi} Y_{l,m}^*(\theta, \phi) W(\theta, \phi) ~ \sin\theta d\theta ~ d\phi
$$

Choose any $\ge d^2$ points $\Omega_i$ and calculate their Wigner function.
Then solve for $W_{l,m}$:
$$
W(\Omega_i) = \sum_{l=0}^{2j} \sum_{m=-l}^{+l} W_{l,m} Y_{l,m}(\Omega_i)
$$
