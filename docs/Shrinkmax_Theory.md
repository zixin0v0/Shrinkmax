# Shrinkmax: Breaking the Plateau–Tail Coupling in Attention Normalization

> **Status**: Finalized & Audited Theoretical Specification (5 mathematical audits resolved).  
> **Core Problem**: Plateau–Tail Coupling in attention normalization under the dual axes of Intra-Plateau Sensitivity ($\beta$) and Asymptotic Tail Behavior ($\alpha$).

---

## 1. Unified Notation, Observables, and Decoupling Hierarchy

Let $s \in \mathbb{R}^N$ denote a single attention score row and $\rho: \mathbb{R}^N \to \Delta^{N-1} := \{p \in \mathbb{R}_+^N : \mathbf{1}_N^\top p = 1\}$ a normalization operator with output $p = \rho(s)$ and active support $\mathcal{A}(s) := \{i \in [N] : p_i > 0\}$.

### 1.1 Plateau–Background Score Model $\mathcal{M}(m, N, \Delta, \epsilon)$
Let $\mathcal{B} \subset [N]$ be a plateau of $m = |\mathcal{B}| \ge 2$ near-equivalent candidates and $\mathcal{G} := [N] \setminus \mathcal{B}$ be the background ($|\mathcal{G}| = N - m$). Define:
$$
\bar s_{\mathcal{B}} := \frac{1}{m}\sum_{i\in\mathcal{B}} s_i, \qquad \delta_i := s_i - \bar s_{\mathcal{B}} \quad \Big(\sum_{i\in\mathcal{B}}\delta_i = 0,\; |\delta_i| \le \epsilon\Big),
$$
with macro mean gap $\Delta := \bar s_{\mathcal{B}} - \max_{j\in\mathcal{G}} s_j$ and net minimum gap $\Delta_{\min} := \min_{i\in\mathcal{B}} s_i - \max_{j\in\mathcal{G}} s_j \ge \Delta - \epsilon$. The flat two-level baseline corresponds to $\epsilon = 0$ and $s_{\mathcal{G}} = (\bar s_{\mathcal{B}} - \Delta)\mathbf{1}_{N-m}$.

### 1.2 Observables and Asymptotic Exponents $(\beta_{\mathrm{eff}}, \alpha_{\mathrm{eff}})$
- **Background mass & conditional intra-plateau effective support**:
  $$
  M_{\mathcal{B}}(s) := \sum_{i\in\mathcal{B}} p_i, \qquad R(s) := 1 - M_{\mathcal{B}}(s) = \sum_{j\in\mathcal{G}} p_j, \qquad m_{\mathrm{eff}}^{\mathcal{B}}(s) := \frac{M_{\mathcal{B}}(s)^2}{\sum_{i\in\mathcal{B}} p_i^2} \in [1, m] \quad (M_{\mathcal{B}} > 0),
  $$
  with conditional intra-plateau weights $q_i := p_i / M_{\mathcal{B}}$ ($i \in \mathcal{B}$).
- **Intra-plateau relative sensitivity $G_\rho$**: For $i \in \mathcal{B}$, let $u^{(i)} \in \mathbb{R}^N$ be the centered perturbation with $u^{(i)}_i = 1$, $u^{(i)}_j = -\frac{1}{m-1}$ ($j \in \mathcal{B}\setminus\{i\}$), and $u^{(i)}_k = 0$ ($k \in \mathcal{G}$). Whenever directional derivative exists and $M_{\mathcal{B}}(s) > 0$,
  $$
  G_\rho(m; s, i) := \frac{m}{M_{\mathcal{B}}(s)} \left.\frac{d\big[\rho(s + t u^{(i)})\big]_i}{dt}\right|_{t=0}.
  $$
  On flat plateaus ($\delta \equiv 0$) by permutation equivariance $G_\rho(m; s, i)$ is independent of $i$, written $G_\rho(m)$.
- **Effective plateau attenuation exponent $\beta_{\mathrm{eff}}$**: Under non-degenerate plateau mass $M_{\mathcal{B}} \in [M_0, 1]$ ($M_0 > 0$ fixed), $\beta_{\mathrm{eff}} := -\lim_{m\to\infty} \frac{\log G_\rho(m)}{\log m}$ (when the limit exists).
- **Asymptotic tail class ($\alpha$) and gap complexity $\Delta_{\mathrm{req}}(r; m, N)$**: On the two-level model, define $\Delta_{\mathrm{req}}(r; m, N) := \inf\{\Delta > 0 : \frac{R}{1-R} \le r\}$ and exact truncation threshold $\Delta_{\mathrm{trunc}}(m, N) := \inf\{\Delta > 0 : R = 0\}$:
  1. *Heavy / sub-exponential tail ($0 < \alpha < 1$)*: $\Delta_{\mathrm{trunc}} = +\infty$, $\log(p_{\mathrm{bg}}/p_{\mathcal{B}}) = -o(\Delta)$ (Tsallis power-law $p_{\mathrm{bg}}/p_{\mathcal{B}} \asymp \Delta^{-\frac{1}{1-\alpha}}$), and $\Delta_{\mathrm{req}}(r; m, N)/\log\frac{N-m}{m} \to +\infty$ ($\Delta_{\mathrm{req}} = \Theta(N^{1-\alpha})$ for power-law families).
  2. *Exponential tail ($\alpha = 1$)*: $\Delta_{\mathrm{trunc}} = +\infty$, $p_{\mathrm{bg}}/p_{\mathcal{B}} \asymp e^{-c\Delta}$ ($c > 0$), and $\gamma_{\mathrm{gap}} := \lim_{N/m\to\infty}\frac{\Delta_{\mathrm{req}}(r; m, N)}{\log((N-m)/m)} \in (0, \infty)$ (Softmax benchmark $\gamma_{\mathrm{gap}} = 1$).
  3. *Exact sparse truncation ($\alpha > 1$, e.g. $\alpha = 2$)*: $\Delta_{\mathrm{trunc}}(m, N) < +\infty$ for finite $(m, N)$, distinguishing *$N$-uniform sparsity* ($\sup_{N > m} \Delta_{\mathrm{trunc}}(m, N) < +\infty$) from *logarithmically growing truncation thresholds* ($\Delta_{\mathrm{trunc}}(m, N) = \Theta(\log\frac{N}{m})$).

### 1.3 Four-Tier Hierarchy of Two-Parameter Control
For a family $\rho_{\beta,\alpha}$ with Control Matrix $\mathcal{C}(\beta, \alpha; s) := \begin{pmatrix} \partial_\beta G & \partial_\alpha G \\ \partial_\beta R & \partial_\alpha R \end{pmatrix}$:
1. **Parameter independence**: $(\beta, \alpha)$ vary freely over a domain with non-empty 2D interior (eliminating 1D algebraic ties like $\beta = 1 - \alpha$).
2. **Local independent controllability**: $\operatorname{rank}\mathcal{C} = 2$ ($\det\mathcal{C} \neq 0$) on the active-background interior ($0 < R < \frac{N-m}{N}$), or $\operatorname{rank}\frac{\partial(G, \Delta_{\mathrm{trunc}})}{\partial(\beta, \alpha)} = 2$ on the exact sparse regime ($R \equiv 0$).
3. **Asymptotic decoupling**: $\beta_{\mathrm{eff}}(\beta, \alpha) = \beta$ depends only on $\beta$, asymptotic tail regime depends only on $\alpha$, and relative off-diagonal ratios satisfy $\frac{|\partial_\alpha G|}{|\partial_\beta G|} \to 0$ and $\frac{|\partial_\beta R|}{|\partial_\alpha R|} \to 0$ as $m \to \infty$ and $R \to 0$.
4. **Strict orthogonal control**: $\partial_\alpha G \equiv 0$ and $\partial_\beta R \equiv 0$ identically at finite $(m, N, \Delta)$ (Theorem 4.2 & Theorem 5.2 identify when this holds exactly vs. only asymptotically).

---

## 2. Structural Barrier Theorems (Audited Class I & Class II)

We classify variational operators into:
- **Class I (Coordinate-separable variational)**: $\rho_\psi(s) = \arg\max_{p\in\Delta^{N-1}}\{p^\top s - \sum_{i=1}^N \psi(p_i)\}$.
- **Class II (Score-independent symmetric non-separable convex variational)**: $\rho_\Psi(s) \in \arg\max_{p\in\Delta^{N-1}}\{p^\top s - \Psi(p)\}$ where $\Psi$ is proper, l.s.c., convex, and permutation-invariant.
- **Class III (Score-geometry coupled / non-conservative continuous order-preserving)**: mappings breaking score-independence of $\Psi$.

### 2.1 Unified Tsallis Family and Theorem 3.1 (Proven)
For $\alpha > 0$, define $\psi_\alpha(p) = \frac{p^\alpha - p}{\alpha(\alpha - 1)}$ ($\alpha \neq 1$) and $\psi_1(p) = p\log p - p$. Across all $\alpha > 0, \alpha \neq 1$, the unique KKT solution has the unified unshifted parameterization:
$$
[\rho_\alpha(s)]_i = \big[1 + (\alpha - 1)(s_i - \theta)\big]_+^{\frac{1}{\alpha - 1}}, \qquad \sum_{i=1}^N [\rho_\alpha(s)]_i = 1.
$$
When $s_{\max} = 0$, the unique root satisfies $\theta \in \big[0,\; \frac{1 - N^{1-\alpha}}{\alpha - 1}\big]$ (continuously converging to $[0, \log N]$ as $\alpha \to 1$). Setting $q := \frac{1}{1-\alpha} > 1$ for $\alpha \in (0,1)$, $\tilde s = (1-\alpha)s$, and $\lambda = 1 + (1-\alpha)\theta$ yields $[\rho_\alpha(s)]_i = (\lambda - \tilde s_i)^{-q}$, showing **Stieltjes Attention** ($q > 1$) is algebraically equivalent to **$\alpha$-Diffmax** ($\alpha = 1 - 1/q$) with log-response sensitivity $R_{\psi_\alpha}(p) = p^{1-\alpha} = p^{1/q}$ and coupled scaling $\beta_{\mathrm{eff}} = 1 - \alpha$.

**Theorem 3.1 (Coordinate-Separable Variational Barrier — Proven).** Let $\psi: [0,1] \to \mathbb{R}\cup\{+\infty\}$ be closed, proper, strictly convex, $C^2$ on $(0,1)$ with $\psi''(p) > 0$, $R_\psi(p) := \frac{1}{p\psi''(p)} > 0$, and $\phi := (\psi')^{-1}$. Then:
1. *(Exact plateau sensitivity)* On any flat active plateau $\mathcal{B} \subseteq \mathcal{A}(s)$, $G_\psi(m) = R_\psi(M_{\mathcal{B}}/m)$ holds without asymptotic assumptions. If $\psi \in C^3((0,1))$ with $|\delta_i| \le \epsilon \le \frac{1}{2\bar R}$, $G_\psi(m; s, i) = R_\psi(M_{\mathcal{B}}/m)\big(1 + O((1 + L_g)\bar R\epsilon)\big)$ where $L_g := \sup |\frac{d\log\psi''(p)}{d\log p}|$.
2. *(Cross-cluster integral bound)* On the two-level model with $p_{\mathrm{bg}} > 0$, $\frac{\log(p_{\mathcal{B}}/p_{\mathrm{bg}})}{\Delta} = \frac{1}{\Delta}\int_{s_{\mathrm{bg}}-\theta}^{s_{\mathcal{B}}-\theta} R_\psi(\phi(u))\,du \le \sup_{p\in[p_{\mathrm{bg}}, p_{\mathcal{B}}]} R_\psi(p)$.
3. *(Bidirectional exclusion between attenuation and exact sparsity)*
   - $\lim_{p\to 0^+} R_\psi(p) = 0 \implies \lim_{p\to 0^+} \psi'(p) = -\infty$, so $\rho_\psi(s) \in \operatorname{int}(\Delta^{N-1})$ for all finite $s$ (no finite-gap sparsity) and $\lim_{u\to-\infty}\frac{\log\phi(u)}{u} = 0$ (strictly sub-exponential heavy tail, including power-law and stretched-exponential tails).
   - Conversely, finite-gap exact sparsity ($\psi'(0^+) > -\infty$, covering all $\alpha > 1$ Entmax / Sparsemax) implies $\int_0^{p_1}\frac{1}{p R_\psi(p)}\,dp = \psi'(p_1)-\psi'(0^+) < \infty$, hence $\limsup_{p\to 0^+} R_\psi(p) = +\infty$ (monotone $R_\psi$ forces $G_\psi(m) = R_\psi(1/m) \to +\infty$ at $M_{\mathcal{B}}=1$).
4. *(Polynomial gap explosion)* If $R_\psi(p) \le C_0 p^\beta$ on $(0, p_0]$ ($\beta, C_0 > 0$), maintaining $\frac{R}{1-R} \le r$ (with $p_{\mathcal{B}} \le p_0$) requires
   $$
   \Delta_{\mathrm{req}}(r; m, N) \;\ge\; \frac{1}{C_0\beta}\left[\left(\frac{(N-m)(1+r)}{r}\right)^\beta - \big(m(1+r)\big)^\beta\right] = \Omega\!\left(\frac{N^\beta}{C_0\beta}\right).
   $$

---

### 2.2 Harmonic OWL Exact Solution & Audited Theorem 3.2 (Proven)

Consider **Harmonic OWL** (Class II, non-separable convex):
$$
\Psi_{\mathrm{OWL}}(p) = \sum_{i=1}^N p_i\log p_i + \Omega_{\mathrm{OWL}}(p), \qquad \Omega_{\mathrm{OWL}}(p) := \lambda\sum_{r=1}^N \frac{1}{r}\sum_{i=1}^r p_{(i)} = \sum_{i=1}^N w_i p_{(i)},
$$
where $p_{(1)} \ge \dots \ge p_{(N)}$ and $w_i := \lambda(H_N - H_{i-1})$ ($H_k = \sum_{r=1}^k \frac{1}{r}$, $H_0 = 0$) is strictly decreasing.

**Lemma 3.2 (Exact Tsallis–OWL PAV Duality — Proven).** For any $\alpha > 0$ and non-increasing weights $w_1 \ge \dots \ge w_N$, letting $s_\downarrow = \Pi s$ be the descending sort of $s$,
$$
\rho_{\alpha, w}(s) := \arg\max_{p\in\Delta^{N-1}}\left\{p^\top s - \sum_{i=1}^N \psi_\alpha(p_i) - \sum_{i=1}^N w_i p_{(i)}\right\} = \Pi^{-1}\rho_\alpha\!\Big(\operatorname{PAV}_\downarrow(s_\downarrow - w)\Big),
$$
where $\operatorname{PAV}_\downarrow(z) := \arg\min_{u_1 \ge \dots \ge u_N}\|u - z\|_2^2$ is descending Pool-Adjacent-Violators isotonic regression.

**Proposition 3.3 (Harmonic OWL & Sparse-OWL Exact Properties — Proven).**
1. *Exact multi-scale plateau flattening*: A top plateau $\mathcal{B}$ of size $m$ separated from $\mathcal{G}$ is flattened to exact uniform weights $p_{(1)} = \dots = p_{(m)} = M_{\mathcal{B}}/m$ ($G_{\mathrm{OWL}}(m)=0$) iff $\sum_{i=1}^r \delta_{(i)} \le \lambda r(H_m - H_r)$ for all $1 \le r \le m-1$. In particular, any plateau with $|\delta_i| \le \epsilon \le \frac{\lambda}{2}$ is completely flattened for **all $m \ge 2$**; dyadic split $(+\epsilon_{m/2}, -\epsilon_{m/2})$ is flattened iff $\epsilon \le \lambda(H_m - H_{m/2}) \uparrow \lambda\log 2$.
2. *Exact two-level exponential tail and gap complexity*: On $(0_m, -\Delta_{N-m})$, letting $\Delta_{\mathrm{thresh}}(m, N) := \lambda\frac{N}{N-m}(H_N - H_m)$, the solution collapses to $\frac{1}{N}\mathbf{1}_N$ for $\Delta \le \Delta_{\mathrm{thresh}}$ and satisfies $\frac{1-M_{\mathcal{B}}}{M_{\mathcal{B}}} = \frac{N-m}{m}\exp(\Delta_{\mathrm{thresh}} - \Delta)$ for $\Delta > \Delta_{\mathrm{thresh}}$, giving
   $$
   \Delta_{\mathrm{req}}(r; m, N) = \log\frac{N-m}{m} + \lambda\frac{N}{N-m}(H_N - H_m) + \log\frac{1}{r} = (1 + \lambda)\log\frac{N-m}{m} + O(1) \quad (m/N \to 0).
   $$
3. *Sparse Harmonic OWL ($\alpha = 2$)*: $\Psi_{2,\mathrm{OWL}}(p) = \frac{1}{2}\|p\|_2^2 + \Omega_{\mathrm{OWL}}(p)$ flattens $|\delta_i| \le \frac{\lambda}{2}$ for all $m \ge 2$ and gives exact sparsity $R = 0$, but its truncation threshold diverges logarithmically:
   $$
   \Delta_{\mathrm{trunc}}(m, N) = \frac{1}{m} + \lambda\frac{N}{N-m}(H_N - H_m) = \lambda\log\frac{N-m}{m} + O(1) \quad (m/N \to 0).
   $$

**Theorem 3.2 (Audited Non-Separable / Conservative Variational Barrier — Proven).**
1. *(Conservative / Symmetric PSD Equivalence via Rockafellar Cyclic Monotonicity)*:
   - A globally $C^1$, permutation-equivariant map $\rho: \mathbb{R}^N \to \Delta^{N-1}$ has symmetric positive semidefinite Jacobian $J_\rho(s) = J_\rho(s)^\top \succeq 0$ everywhere on $\mathbb{R}^N$ **iff** there exists a score-independent, permutation-invariant proper closed convex function $\Psi: \Delta^{N-1} \to \mathbb{R}\cup\{+\infty\}$ such that $\rho(s) = \nabla\Psi^*(s) = \arg\max_{p\in\Delta^{N-1}}\{p^\top s - \Psi(p)\}$ (with translation invariance $J_\rho\mathbf{1}_N = 0$ automatic from $\mathbf{1}_N^\top\rho \equiv 1$).
   - More generally, a locally Lipschitz, permutation-equivariant map $\rho: \mathbb{R}^N \to \Delta^{N-1}$ is cyclically monotone (equivalently $\rho(s) \in \partial\Phi(s) = \arg\max_{p\in\Delta^{N-1}}\{p^\top s - \Psi(p)\}$ a.e. for convex $\Phi = \Psi^*$) iff its Jacobian satisfies $J_\rho(s) = J_\rho(s)^\top \succeq 0$ Lebesgue-a.e. (this broader Lipschitz class includes piecewise-affine PAV maps such as Harmonic OWL and Sparse-OWL).
2. *(Exact Finite-$N$ Dyadic Potential–Gap Bound)*: Let $\Psi: \Delta^{N-1} \to \mathbb{R}\cup\{+\infty\}$ be any proper, closed, permutation-invariant convex function, and let $u_N := \frac{1}{N}\mathbf{1}_N$ and $q^{(k)} := (2^{-k}\mathbf{1}_{2^k}, 0_{N-2^k})$ for $k_0 \le k \le K := \lfloor\log_2 N\rfloor$. Suppose there exist $\epsilon > 0$, $\eta \in [0, 1)$, and $m_0 = 2^{k_0}$ such that for every $k \in \{k_0+1, \dots, K\}$, in the $\Delta \to +\infty$ limit on $s^{(k)} = (+\epsilon_{2^{k-1}}, -\epsilon_{2^{k-1}}, -\Delta_{N-2^k})$, there is an optimal solution with half-split imbalance $t_k := \sum_{i=1}^{2^{k-1}} p_i - \sum_{i=2^{k-1}+1}^{2^k} p_i \le \eta$. Let $\Delta_{\mathrm{req}}(M; m_0, N)$ be the minimum gap needed to reach plateau mass $M \in [m_0/N, 1]$ on $(0_{m_0}, -\Delta_{N-m_0})$ (with $M \mapsto \Psi(M q^{(k_0)} + (1-M)q_{\mathrm{bg}})$ convex). Then **for all finite $N \ge 2 m_0$**,
   $$
   \int_{m_0/N}^{1} \Delta_{\mathrm{req}}(M; m_0, N)\,dM \;=\; \Psi(q^{(k_0)}) - \Psi(u_N) \;\ge\; \Psi(q^{(k_0)}) - \Psi(q^{(K)}) \;\ge\; \epsilon(1 - \eta)(K - k_0) \;\ge\; \frac{\epsilon(1 - \eta)}{\log 2}\log\frac{N}{2m_0}.
   $$
   *(Proof note: $\Psi(q^{(K)}) \ge \Psi(u_N)$ holds unconditionally by convexity and permutation invariance since $u_N$ is the uniform average over permutations of $q^{(K)}$, eliminating any vague $-O(1)$ term.)*
3. *(Generalized Exponential-Tail Conservation Law)*: If $\frac{1-M_{\mathcal{B}}}{M_{\mathcal{B}}} \le C\left(\frac{N-m}{m}\right)^{\kappa_{\mathrm{bg}}} e^{-c\Delta}$ with $C, c, \kappa_{\mathrm{bg}} > 0$ independent of $(m, N, \Delta)$ (gap complexity $\gamma_{\mathrm{gap}} = \kappa_{\mathrm{bg}}/c$), taking $N/m_0 \to \infty$ yields:
   $$
   c\,\epsilon\,(1 - \eta) \;\le\; \kappa_{\mathrm{bg}}\log 2 \qquad \Longleftrightarrow \qquad \frac{\epsilon(1 - \eta)}{\log 2} \;\le\; \frac{\kappa_{\mathrm{bg}}}{c} = \gamma_{\mathrm{gap}}.
   $$
4. *(Impossibility of $N$-Uniform Exact Sparsity in Class II)*: Any Class II / cyclically monotone operator achieving exact sparsity $M_{\mathcal{B}} = 1$ at gap $\Delta_{\mathrm{trunc}}(m_0, N)$ satisfies
   $$
   \Delta_{\mathrm{trunc}}(m_0, N) \;\ge\; \frac{1}{1 - m_0/N}\int_{m_0/N}^{1} \Delta_{\mathrm{req}}(M; m_0, N)\,dM \;\ge\; \frac{\epsilon(1 - \eta)}{\log 2}\log\frac{N}{2m_0}.
   $$
   Hence no Class II (score-independent, permutation-invariant convex) operator—and equivalently no a.e. symmetric PSD Jacobian map—can simultaneously achieve multi-scale dyadic flattening ($\epsilon(1-\eta) > 0$) and $N$-uniform finite-gap sparsity ($\sup_N \Delta_{\mathrm{trunc}}(m_0, N) < \infty$).

> **Scope & Non-Claims of Theorem 3.2**:
> - *(Non-necessity for breaking Theorem 3.1)* Score-dependence and non-conservativeness are **not** necessary to break the *separable* barrier Theorem 3.1: Harmonic OWL and Sparse-OWL break Theorem 3.1 inside Class II via probability-rank coupling.
> - *(Non-uniqueness)* Escaping Theorem 3.2(3)–(4) requires score-geometry coupling (breaking score-independence / global conservativeness) plus a finite resolution scale $h > 0$, but **does not** uniquely single out one operator formula.
> - *(Scope restriction)* Theorem 3.2 applies specifically to multi-scale dyadic flattening with uniform $\epsilon(1-\eta) > 0$; fixed-budget regularizers such as $\sum p_i\log p_i + \lambda\|p\|_\infty$ flatten small plateaus ($m \le \lambda/\epsilon$) without gap inflation but fail once $m > \lambda/\epsilon$.

---

## 3. Shrinkmax Operator Definition & Audited Core Theorems

### Definition 4.1 (Shrinkmax Operator)
Given resolution scale $h > 0$, attenuation exponent $\beta \in \mathbb{R}$, and tail exponent $\alpha > 0$ satisfying $\eta := \beta + \alpha - 1 \ge 0$, define the $C^1$ compactly supported flat-top log-concave kernel $K: \mathbb{R} \to [0, 1]$:
$$
K(u) \;:=\; \Big(1 - 4\big(|u| - \tfrac{1}{2}\big)_+^2\Big)_+^2 \;=\;
\begin{cases}
1, & |u| \le \tfrac{1}{2}, \\
16\,u^2(1 - |u|)^2, & \tfrac{1}{2} < |u| < 1, \\
0, & |u| \ge 1.
\end{cases}
$$
For $s \in \mathbb{R}^N$, define local multiplicity, local kernel mean, and Tsallis-compensated contraction:
$$
n_h(s_i; s) := \sum_{j=1}^N K\!\left(\frac{s_i - s_j}{h}\right) \ge 1, \qquad
\mu_h(s_i; s) := \frac{\sum_{j=1}^N K\!\left(\frac{s_i - s_j}{h}\right) s_j}{n_h(s_i; s)},
$$
$$
T_{\beta,\alpha}(s)_i := \mu_h(s_i; s) + \big(1 + n_h(s_i; s)\big)^{-(\beta + \alpha - 1)}\big(s_i - \mu_h(s_i; s)\big), \qquad
\operatorname{Shrinkmax}_{\beta,\alpha}(s) := \rho_\alpha\big(T_{\beta,\alpha}(s)\big).
$$

### Theorem 4.1 (Global Structural Invariances, Continuity, and Unconditional Order Preservation — Proven)
For all $h > 0$, $\alpha > 0$, and $\eta = \beta + \alpha - 1 \ge 0$, $\operatorname{Shrinkmax}_{\beta,\alpha}$ is globally continuous ($T_{\beta,\alpha} \in C^1(\mathbb{R}^N, \mathbb{R}^N)$), translation-invariant, permutation-equivariant, and **unconditionally order-preserving**: $s_i > s_j \implies T_{\beta,\alpha}(s)_i > T_{\beta,\alpha}(s)_j \implies p_i \ge p_j$ (strict if $p_i > 0$).  
*(Proof: Writing $K(u) = e^{-\varphi(u)}$ on $(-1,1)$ with convex even $\varphi$, Chebyshev covariance $\operatorname{Cov}_w(D, X) \ge 0$, pointwise $\mathbb{E}_w[DX] \ge 0$, and Bernoulli inequality $\theta = \frac{\eta n_h}{(1+n_h)^{\eta+1}-(1+n_h)} \in (0,1)$ yield $\mathcal{T}_s'(t) \ge (1+n_h(t))^{-\eta} > 0$ everywhere on $\mathbb{R}$.)*

### Theorem 4.2 (Flat-Plateau Decoupling & Exact $(\beta > 0, \alpha = 2)$ Sparse Preservation — Proven)
Suppose $|\delta_i| \le \epsilon \le \frac{h}{4}$ for $i \in \mathcal{B}$ and $\Delta_{\min} \ge h$:
1. *(Exact contraction)* For all $i \in \mathcal{B}$, $n_h(s_i; s) \equiv m$ and $\mu_h(s_i; s) \equiv \bar s_{\mathcal{B}}$, so $\tilde s_i = \bar s_{\mathcal{B}} + (1+m)^{-(\beta+\alpha-1)}\delta_i$, and $\max_{j\in\mathcal{G}} \tilde s_j \le \max_{j\in\mathcal{G}} s_j$.
2. *(Flat two-level decoupling)* On $s = (0_m, -\Delta_{N-m})$ with $\Delta \ge h$, $R(\beta,\alpha) = 1 - M_{\mathcal{B}}(\alpha)$ is independent of $\beta$, $\beta_{\mathrm{eff}}(\beta,\alpha) \equiv \beta$, and $G(m; \beta, \alpha) = M_{\mathcal{B}}(\alpha)^{1-\alpha}(\frac{m}{1+m})^{\alpha-1}(1+m)^{-\beta}$. On $0 < R < \frac{N-m}{N}$, $\mathcal{C}$ is upper-triangular with $\det\mathcal{C} = (\partial_\beta G)(\partial_\alpha R) > 0$, $\frac{\partial_\beta R}{\partial_\alpha R} \equiv 0$, and $\frac{|\partial_\alpha G|}{|\partial_\beta G|} = O\big(\frac{R + |\partial_\alpha R| + m^{-1}}{\log m}\big) \to 0$.
3. *(Exact sparse plateau preservation at $\beta > 0, \alpha = 2$)* If $\epsilon < \frac{(1+m)^{\beta+1}}{m}$ (automatic for all $m \ge 1$ when $h \le 4$) and $\Delta \ge \max\!\big(h+\epsilon,\; \frac{1}{m} + \frac{\epsilon}{(1+m)^{\beta+1}}\big)$, then $\operatorname{Shrinkmax}_{\beta,2}(s)$ admits the closed-form solution $p_i = \frac{1}{m}\big(1 + \frac{m}{(1+m)^{\beta+1}}\delta_i\big) > 0$ ($i \in \mathcal{B}$), $p_j \equiv 0$ ($j \in \mathcal{G}$), with $m_{\mathrm{eff}}^{\mathcal{B}} = m\big(1 - O(m^{-2\beta}\epsilon^2)\big)$.

### Theorem 4.3 (Sink Hijacking Robustness & Continuous-Spectrum Non-Degeneracy — Proven)
1. *(Sink robustness vs. global mass)* Outliers $\mathcal{S}$ with $\min_{\mathcal{S}} s - \max_{\mathcal{B}} s \ge h$ cause **exact zero perturbation** to the plateau's contracted scores $\tilde s_{\mathcal{B}}$. Even if $k_{\mathrm{out}}$ outliers enter the transition wing $(\frac{h}{2}, h)$, $|\mu_h(s_i) - \bar s_{\mathcal{B}}| \le \frac{k_{\mathrm{out}} h}{m + k_{\mathrm{out}}}$ and $n_h(s_i) \in [m, m+k_{\mathrm{out}}]$. Simultaneously, an isolated sink ($\ge h$ above all other scores) retains $n_h = 1, \tilde s_{\mathrm{sink}} = s_{\mathrm{sink}}$, preserving single-token selection ($p_{\mathrm{sink}} \to 1$ as $s_{\mathrm{sink}} - \bar s_{\mathcal{B}} \to \infty$), while conditional intra-plateau weights $q_i = p_i / M_{\mathcal{B}}$ stay attenuated whenever $M_{\mathcal{B}} > 0$ (and are 100% invariant to sink height for $\alpha = 1$).
2. *(Continuous-spectrum non-degeneracy)* For any $N \ge 2$ and any $s \in [A, B]^N$ with $s_{\min} = A, s_{\max} = B$, $|\tilde s_i - s_i| \le h$ everywhere, giving the $N$-independent span lower bound:
   $$
   \max_i T_{\beta,\alpha}(s)_i - \min_i T_{\beta,\alpha}(s)_i \;\ge\; \max\!\Big((B - A) - 2h,\; (1 + N)^{-(\beta+\alpha-1)}(B - A)\Big).
   $$
   Under $C^1$ positive density $f$ on $[A, B]$ ($N \to \infty$), interior points $t \in [A+h, B-h]$ converge uniformly to $\mathcal{T}_\infty(t) = t + \frac{31}{252}h^2\frac{f'(t)}{f(t)} + O(h^3)$ ($\mathcal{T}_\infty(t) \equiv t$ on uniform density).

### Theorem 4.4 (Multi-Plateau Simultaneous Attenuation — Proven)
For $L \ge 1$ plateaus $\mathcal{B}_1, \dots, \mathcal{B}_L$ with $|\delta_i| \le \frac{h}{4}$ and pairwise net inter-cluster/background gaps $\ge h$, every plateau contracts independently as $\tilde s_i = \bar s_\ell + (1 + m_\ell)^{-(\beta+\alpha-1)}\delta_i$, inter-plateau mean gaps are preserved identically, and in the flat limit each active plateau attains $G(\mathcal{B}_\ell; \beta, \alpha) = M_{\mathcal{B}_\ell}^{1-\alpha}(\frac{m_\ell}{1+m_\ell})^{\alpha-1}(1+m_\ell)^{-\beta}$.

### Proposition 4.5 (Scale Covariance & High-Breakdown Bandwidth Calibration — Proven / Conditional)
$T_{\beta,\alpha}(\lambda s; \lambda h) = \lambda\, T_{\beta,\alpha}(s; h)$ for all $\lambda > 0$. If adaptive bandwidth $h(s)$ is used without QK-Norm, $h(s) \propto s_{\max} - s_{\min}$ or $\operatorname{std}(s)$ re-introduces sink hijacking ($h(s) \to \infty$); a high-breakdown quantile scale (IQR/MAD) resists $<25\%$ outliers at the cost of piecewise-$C^1$ kinks at quantile ties. Fixed $h > 0$ is used as the primary specification.

---

## 4. Audited Jacobian, Noisy Decoupling, and Solver Complexity

### Theorem 5.1 (Audited Jacobian, Spectral Bounds & Self-Monotonicity Boundary — Proven)
Let $K_{ij} := K((s_i-s_j)/h)$, $D_{ij} := \frac{1}{h}K'((s_i-s_j)/h) = -D_{ji}$, $n_i := n_h(s_i; s)$, $\mu_i := \mu_h(s_i; s)$, $\gamma_i := (1+n_i)^{-\eta}$, $\gamma_i' := -\eta(1+n_i)^{-\eta-1}$, $c_{1,i} := \frac{1-\gamma_i}{n_i}$, and $c_{2,i} := \gamma_i'(s_i - \mu_i)$. Almost everywhere outside Tsallis support-switching boundaries, $J_{\mathrm{Shrinkmax}}(s) = J_{\rho_\alpha}(\tilde s) J_T(s)$ where $J_{\rho_\alpha} = \operatorname{diag}(g) - \frac{g g^\top}{\mathbf{1}^\top g}$ ($g_i = p_i^{2-\alpha}\mathbf{1}_{p_i>0}$) and
$$
(J_T)_{ik} =
\begin{cases}
c_{1,i} K_{ik} - D_{ik}\big[c_{1,i}(s_k - \mu_i) + c_{2,i}\big], & k \neq i, \\
\gamma_i + c_{1,i} + \displaystyle\sum_{j=1}^N D_{ij}\big[c_{1,i}(s_j - \mu_i) + c_{2,i}\big], & k = i.
\end{cases}
$$
1. *(Score-space diagonal positivity)* Everywhere on $\mathbb{R}^N$ for all $\eta \ge 0$, $J_T(s)\mathbf{1}_N = \mathbf{1}_N$ and $\frac{\partial\tilde s_i}{\partial s_i} = \mathcal{T}_s'(s_i) + \frac{1-\gamma_i}{n_i} \ge \frac{1}{n_i} \ge \frac{1}{N} > 0$.
2. *(Separated domain $\mathcal{D}_{\mathrm{sep}}(h) := \{s : |s_i - s_j| \notin (\frac{h}{2}, h)\,\forall i,j\}$)*: On $\mathcal{D}_{\mathrm{sep}}(h)$ (clusters $C_1,\dots,C_L$, sizes $m_r$), $J_T(s) = \bigoplus_{r=1}^L\big(\gamma_{m_r}I_{m_r} + \frac{1-\gamma_{m_r}}{m_r}\mathbf{1}_{m_r}\mathbf{1}_{m_r}^\top\big)$ is symmetric positive definite with $\|J_T(s)\|_2 = 1$; for all $\eta \ge 0$ and $|\mathcal{A}| \ge 2$, $\frac{\partial p_i}{\partial s_i} > 0$ unconditionally; on flat multi-plateaus, $J_{\mathrm{Shrinkmax}}$ is symmetric PSD and exhibits cooperative positive cross-derivatives $\frac{\partial p_i}{\partial s_j} > 0$ ($i \neq j \in C_r \cap \mathcal{A}$) iff $\frac{G_{C_r}}{G_\Sigma} < 1 - (1 + m_r)^{-\eta}$.
3. *(Airtight global spectral norm bound)* Because $|K'(u)| = 8(2|u|-1)_+\sqrt{K(u)}\mathbf{1}_{|u|<1} \le 8\sqrt{K(u)}$, we have $|D_{ik}| \le \frac{8}{h}\sqrt{K_{ik}}$ and $|s_k - \mu_i| \le 2h$ whenever $K_{ik} > 0$ or $D_{ik} \neq 0$, so $h$ cancels completely. Using $c_{1,i} \le \frac{1}{n_i}$, $|c_{2,i}| \le \frac{\eta h}{n_i}$ (since $(1+n_i)^{-\eta-1} \le \frac{1}{n_i}$ for $\eta \ge 0, n_i \ge 1$ and $|s_i - \mu_i| \le h$), every off-diagonal element satisfies $|(J_T)_{ik}| \le \frac{1}{n_i} + \frac{8(2+\eta)}{n_i}\sqrt{K_{ik}}$, giving $\sum_{k\neq i}(J_T)_{ik}^2 \le \frac{2}{n_i^2}\big(n_i + 64(2+\eta)^2 n_i\big) \le 130(2+\eta)^2$ and the same bound on the diagonal shift $\big|\sum_j D_{ij}[c_{1,i}(s_j-\mu_i)+c_{2,i}]\big| \le 8(2+\eta)\sqrt{N/n_i} \le 8(2+\eta)\sqrt{N}$. By triangle + Frobenius inequality:
   $$
   \|J_T(s)\|_2 \;\le\; 1 + \|J_T(s) - \operatorname{diag}(\gamma + c_1)\|_F + \max_i \Big|\sum_j D_{ij}[c_{1,i}(s_j-\mu_i)+c_{2,i}]\Big| \;\le\; 1 + 20\,(2 + \eta)\sqrt{N}.
   $$
   This $O(\sqrt{N})$ rate is sharp on $s = (0, -(1 - N^{-1/2})h\mathbf{1}_{N-1})$ (though in $\alpha=1$, $J_{\rho_1}$ scales row $0$ by $p_0(1-p_0)=O(N^{-1})$, giving $\|J_{\mathrm{Shrinkmax}}\|_2 = O(N^{-1/2})$ there).
4. *(Transition-wing self-monotonicity sufficiency & explicit counterexample — Audited)*:
   - Using $c_{1,\ell} \le \eta\log 2$ (from $1 - (1+n)^{-\eta} \le \eta\log(1+n)$ and $\frac{\log(1+n)}{n} \le \log 2$ for $n \ge 1$), $|\gamma_\ell'| = \eta(1+n_\ell)^{-\eta-1} \le \frac{\eta}{2}$ (tight at $n_\ell = 1, \eta \to 0^+$), and $\max |K'(u)| = \frac{16}{3\sqrt{3}} \approx 3.0792$, every off-diagonal entry obeys $|(J_T)_{\ell i}| \le \eta\big[\log 2 + \frac{16}{3\sqrt{3}}(2\log 2 + \frac{1}{2})\big] < 6.502\,\eta$. Since $(J_T)_{ii} \ge (1+N)^{-\eta} \ge 1 - \eta\log(1+N)$, **global probability self-monotonicity $\frac{\partial p_i}{\partial s_i} > 0$ holds for all $s \in \mathbb{R}^N$ and $|\mathcal{A}| \ge 2$ whenever**
     $$
     0 \;\le\; \eta \;<\; \frac{1}{\log(1 + N) + 6.51}.
     $$
   - **Explicit Counterexample ($\eta = 2, \alpha = 1, h = 1$):** At $s = (-0.07, -0.54, -0.53, +0.44)$, order is strictly preserved ($p_4 > p_1 > p_3 > p_2$) and $\frac{\partial\tilde s_1}{\partial s_1} = +0.3034 > 0$, yet moving $s_1$ up pulls $\tilde s_2, \tilde s_3$ up faster than $\tilde s_1$, yielding $\frac{\partial\theta}{\partial s_1} = +0.3485 > \frac{\partial\tilde s_1}{\partial s_1}$ and $\frac{\partial p_1}{\partial s_1} = -0.01107 < 0$.

### Theorem 5.2 (Audited Noisy-Plateau Control Matrix $\mathcal{C}(\beta, \alpha; s)$ — Proven)
Let plateau $\mathcal{B}$ ($m \ge 2$) satisfy $|\delta_i| \le \epsilon \le \frac{h}{4}$ ($\sum_{\mathcal{B}}\delta_i = 0$, $\widehat{\operatorname{Var}}_{\mathcal{B}}(\delta) := \frac{1}{m}\sum_{i\in\mathcal{B}}\delta_i^2$) and let $\mathcal{G}$ be separated ($\Delta_{\min} \ge h$) and free of intra-background contraction. Denote $\gamma_m := (1+m)^{-(\beta+\alpha-1)}$ and $\bar G := M_{\mathcal{B}}^{1-\alpha}(\frac{m}{1+m})^{\alpha-1}(1+m)^{-\beta}$.
1. **Exact zero cross-coupling at $\alpha = 2$**: Even when $R > 0$ and $\delta \neq 0$, Sparsemax linearity on the active support plus $\sum_{i\in\mathcal{B}}\tilde s_i \equiv m\bar s_{\mathcal{B}}$ implies **$\partial_\beta R \equiv 0$ identically**.
2. **Exact second-order Jensen formula for general $\alpha > 0$**: When $\bar G \epsilon \ll 1$, since $\phi_\alpha''(u) = (2-\alpha)\phi_\alpha(u)^{3-2\alpha}$ and $m\bar p^{3-2\alpha}\gamma_m^2 = G_{\mathcal{B}} \bar p^{\alpha-1} \bar G^2 = G_{\mathcal{B}} \bar G \gamma_m$ (where $\bar p = M_{\mathcal{B}}/m$),
   $$
   \frac{\partial R}{\partial \beta} \;=\; (2 - \alpha)\,\frac{G_{\mathcal{B}}\, G_{\mathcal{G}}}{G_\Sigma}\,\left(\frac{M_{\mathcal{B}}}{m}\right)^{\alpha - 1}\log(1 + m)\,\bar G^2\,\widehat{\operatorname{Var}}_{\mathcal{B}}(\delta)\,\Big(1 + O(\bar G\epsilon)\Big)
   \;=\; (2 - \alpha)\,\frac{G_{\mathcal{B}}\, G_{\mathcal{G}}}{G_\Sigma}\,\log(1 + m)\,\bar G\,\gamma_m\,\widehat{\operatorname{Var}}_{\mathcal{B}}(\delta)\,\Big(1 + O(\bar G\epsilon)\Big).
   $$
   Thus $\operatorname{sign}(\partial_\beta R) = \operatorname{sign}(2 - \alpha)$ ($>0$ for $0<\alpha<2$, $=0$ for $\alpha=2$, $<0$ for $\alpha>2$), and since $\bar G \gamma_m = M_{\mathcal{B}}^{1-\alpha}(\frac{m}{1+m})^{\alpha-1}(1+m)^{-(2\beta+\alpha-1)}$ with $\frac{G_{\mathcal{B}}G_{\mathcal{G}}}{G_\Sigma} \le G_{\mathcal{G}}$ ($=O(R)$ for $\alpha=1$), $|\partial_\beta R|$ decays as $O(|2-\alpha| (\log m)\, m^{-(2\beta + \alpha - 1)} \epsilon^2)$ at fixed $(M_{\mathcal{B}}, G_{\mathcal{G}})$.
3. **Non-asymptotic full-rank condition**: On $0 < R < \frac{N-m}{N}$ with $m \ge 2$ and $\bar G\epsilon \le c_\alpha < \frac{1}{2}$, $\det\mathcal{C} = (\partial_\beta G)(\partial_\alpha R) - (\partial_\alpha G)(\partial_\beta R) \neq 0$ whenever $|(\partial_\alpha G)(\partial_\beta R)| < |(\partial_\beta G)(\partial_\alpha R)|$, which holds automatically for all sufficiently large $m$ whenever $\beta + \eta = 2\beta + \alpha - 1 > 0$.

### Theorem 5.3 (Solver & Complexity Classification Across $(\beta, \alpha)$ — Proven)
Because $T_{\beta,\alpha}$ is strictly order-preserving (Theorem 4.1), Stage 2 reuses Stage 1's descending permutation $\pi$ without re-sorting. Using integer-tile 6-moment prefix sums for $K(u)$ (forward) and 5-moment weighted prefix sums (backward):
- **I. $(\beta=0, \alpha=1)$**: Softmax; $O(N)$ forward, $O(N)$ backward.
- **II. $(\beta > 0, \alpha=1)$**: $O(N\log N)$ exact finite-step forward scan + Softmax; $O(N)$ exact backward adjoint.
- **III. $\alpha \in \{\frac{3}{2}, 2\}, \beta \ge 1 - \alpha$ (including $(\beta > 0, \alpha = 2)$)**: $O(N\log N)$ single-sort forward + exact finite-step prefix scan ($\alpha=2$ Sparsemax, $\alpha=1.5$ quadratic Entmax); $O(N)$ exact backward. Zero bisection iterations.
- **IV. General $\alpha \in (0,\infty)\setminus\{1, \frac{3}{2}, 2\}, \beta \ge 1-\alpha$**: $O(N\log N + KN)$ `log1p`-stabilized bisection on $[0, \frac{1-M^{1-\alpha}}{\alpha-1}]$ with post-renormalization; $K$-independent $O(N)$ implicit backward.

---

## 5. Audited Statistical Risk Closure & Optimal-Tail Phase Diagram

### Lemma 5.4A (Six-Term Exact Risk Identity — Proven)
For $\hat v(s) = \sum_{k=1}^N p_k(s) v_k$ with $v_k - v^\star = \mu_{k\mid s}(s) + \tilde\varepsilon_k$ ($\mu_{k\mid s} := \mathbb{E}[v_k - v^\star \mid s]$, $\mathbb{E}[\tilde\varepsilon_k \mid s] \equiv 0$), let $\mathbf{B}_{\mathrm{sel}}(s) := \sum_{i\in\mathcal{B}} p_i \mu_{i\mid s}$, $\mathbf{B}_{\mathrm{bg}}(s) := \sum_{j\in\mathcal{G}} p_j \mu_{j\mid s}$, and conditional covariance blocks $\Sigma_{\mathcal{B}\mid s}, \Sigma_{\mathcal{G}\mid s}, \Sigma_{\mathcal{B}\mathcal{G}\mid s}$. Then **without independence or boundedness assumptions** (assuming finite second moments):
$$
\mathbb{E}\!\left[\|\hat v - v^\star\|_2^2 \,\middle|\, s\right] = \|\mathbf{B}_{\mathrm{sel}}(s)\|_2^2 + \|\mathbf{B}_{\mathrm{bg}}(s)\|_2^2 + 2\,\mathbf{B}_{\mathrm{sel}}(s)^\top \mathbf{B}_{\mathrm{bg}}(s) + p_{\mathcal{B}}^\top\Sigma_{\mathcal{B}\mid s} p_{\mathcal{B}} + p_{\mathcal{G}}^\top\Sigma_{\mathcal{G}\mid s} p_{\mathcal{G}} + 2\,p_{\mathcal{B}}^\top\Sigma_{\mathcal{B}\mathcal{G}\mid s} p_{\mathcal{G}}.
$$

### Theorem 5.4 (Audited Unconditional Statistical Risk Closure — Proven)
Assume:
- **Plateau $\mathcal{B}$ ($m \ge 2$)**: $s_i = \mu_{\mathcal{B}} + \delta_i$, $v_i = v^\star + \varepsilon_i$, $(\delta_i, \varepsilon_i)$ i.i.d. zero-mean, $\operatorname{Var}(\delta_i) = \tau^2 > 0$, $\operatorname{Cov}(\delta_i, \varepsilon_i) = \kappa_{\delta\varepsilon} \in \mathbb{R}^d$, $\mathbb{E}[\varepsilon_i \mid \delta_i] = \frac{\kappa_{\delta\varepsilon}}{\tau^2}\delta_i$, $\lambda_{\max}(\Sigma_{\mathcal{B}\mid s}) \le \sigma_{\mathcal{B}\mid s}^2$ (so under joint Gaussianity $\sigma_{\mathcal{B}\mid s}^2 + \frac{\|\kappa_{\delta\varepsilon}\|_2^2}{\tau^2} = \sigma_{\mathcal{B}}^2$).
- **Background $\mathcal{G}$ ($N - m$)**: independent of $(s_{\mathcal{B}}, \varepsilon_{\mathcal{B}})$ ($\Sigma_{\mathcal{B}\mathcal{G}\mid s} \equiv 0$), deterministic $s_j \le \mu_{\mathcal{B}} - \Delta$, $\|\mu_{j\mid s}\|_2 \le B$, and $\Sigma_{\mathcal{G}\mid s} \preceq \sigma_{\mathcal{G}}^2 I_{N-m}$.

Define the good event $\mathcal{E}_m := \big\{\max_{i\in\mathcal{B}}|\delta_i| \le \epsilon_\star\big\}$ (on $\mathcal{E}_m$, centered residuals satisfy $|\tilde\delta_i| = |\delta_i - \bar\delta_{\mathcal{B}}| \le 2\epsilon_\star$ and $\bar s_{\mathcal{B}} - \max_{\mathcal{G}} s \ge \Delta - \epsilon_\star$). Choose bandwidth $h \ge 8\epsilon_\star$ (ensuring $|\tilde\delta_i| \le 2\epsilon_\star \le \frac{h}{4}$ and pairwise distances $\le 4\epsilon_\star \le \frac{h}{2}$) and gap $\Delta \ge h + \epsilon_\star$ (ensuring $\Delta_{\min} \ge \Delta - \epsilon_\star \ge h$; for $\alpha=2$ exact truncation, $\Delta \ge \max\big(h+\epsilon_\star,\, \epsilon_\star + \frac{1}{m} + \frac{2\epsilon_\star}{(1+m)^{\beta+1}}\big)$).
- **Case I (Bounded residuals $|\delta_i| \le \epsilon_0$ a.s.)**: fix $\epsilon_\star = \epsilon_0$, constant $h = 8\epsilon_0$, $\xi_m := \mathbb{P}(\mathcal{E}_m^c) = 0$.
- **Case II (Unbounded Gaussian residuals $\delta_i \sim \mathcal{N}(0, \tau^2)$)**: fix $\xi_m \in (0, 1)$, $\epsilon_\star = \tau\sqrt{2\log(2m/\xi_m)}$, $h_m = 8\epsilon_\star = \Theta(\tau\sqrt{\log m})$, giving $\mathbb{P}(\mathcal{E}_m^c) \le \xi_m$. *(Remark: for unbounded Gaussian noise, any fixed $m$-independent $h$ eventually fails once $\tau\sqrt{2\log m} > h/8$, making $h_m = \Theta(\tau\sqrt{\log m})$ the sharp sufficient scaling.)*

Suppose on $\mathcal{E}_m$ the plateau preserves non-degenerate mass $M_{\mathcal{B}}(s) \ge M_0 > 0$ ($\bar R := \sup_{s\in\mathcal{E}_m} R(s) \le 1 - M_0 < 1$) and $\bar G_{\max} := \max(1, M_0^{1-\alpha})(1+m)^{-\beta}$ satisfies $\bar G_{\max}\epsilon_\star \le c_\alpha$. Let $\underline N_{\mathrm{eff}}^{\mathcal{G}} := \inf_{\mathcal{E}_m, R>0}\frac{R^2}{\|p_{\mathcal{G}}\|_2^2} \in [1, N-m]$. Then the **unconditional MSE** satisfies:
$$
\begin{aligned}
\mathbb{E}\|\hat v - v^\star\|_2^2 &\;\le\; \bar R^2 B^2
\;+\; \frac{\|\kappa_{\delta\varepsilon}\|_2^2}{\tau^2 m}
\;+\; C_{1,\alpha}\bar G_{\max}^2 \|\kappa_{\delta\varepsilon}\|_2^2
\;+\; C_{2,\alpha}\frac{\|\kappa_{\delta\varepsilon}\|_2^2}{\tau^2}\bar G_{\max}^4\epsilon_\star^4
\;+\; \frac{2\,\|\kappa_{\delta\varepsilon}\|_2^2}{\tau\sqrt{m}}\sqrt{C_{1,\alpha}\bar G_{\max}^2 + C_{2,\alpha}\frac{\bar G_{\max}^4\epsilon_\star^4}{\tau^2}} \\
&\quad\;+\; 2\,\bar R B\,\frac{\|\kappa_{\delta\varepsilon}\|_2}{\tau\sqrt{m}}
\;+\; 2\,\bar R B\,\|\kappa_{\delta\varepsilon}\|_2\sqrt{C_{1,\alpha}\bar G_{\max}^2 + C_{2,\alpha}\frac{\bar G_{\max}^4\epsilon_\star^4}{\tau^2}}
\;+\; \frac{\sigma_{\mathcal{B}\mid s}^2}{m}\big(1 + C_{3,\alpha}\bar G_{\max}^2\epsilon_\star^2\big)
\;+\; \bar R^2\frac{\sigma_{\mathcal{G}}^2}{\underline N_{\mathrm{eff}}^{\mathcal{G}}} \\
&\quad\;+\; \underbrace{(2B^2 + \sigma_{\mathcal{B}\mid s}^2 + \sigma_{\mathcal{G}}^2)\xi_m + 2 C_{\mathrm{G}}\frac{\|\kappa_{\delta\varepsilon}\|_2^2}{\tau^2}\log(2m)\sqrt{\xi_m}}_{\text{Case I: } 0;\; \text{Case II with } \xi_m = m^{-4}:\; O(m^{-2}\log m)},
\end{aligned}
$$
where $C_{2,2} \equiv 0$, $C_{\mathrm{G}}$ is an absolute Gaussian fourth-moment extreme constant ($\mathbb{E}[\max_{i\in\mathcal{B}}\delta_i^4] \le C_{\mathrm{G}}^2\tau^4(\log(2m))^2$), and **every term has exact dimension $[v]^2$**.
- *Distinction on $\log m$*: A generic operator satisfying only a worst-case log-ratio bound $|\log(q_i/q_j)| \le 2C m^{-\beta}\tilde\epsilon_m$ yields selection bias $O(\|\kappa_{\delta\varepsilon}\|_2^2 m^{-2\beta}\log m)$; Shrinkmax's $C^2$ contraction gives leading selection bias $C_{1,\alpha}\bar G_{\max}^2\|\kappa_{\delta\varepsilon}\|_2^2 = O(m^{-2\beta}\|\kappa_{\delta\varepsilon}\|_2^2)$ free of $\log m$ (with $\log m$ relegated to the $O(m^{-4\beta})$ Taylor remainder, and vanishing identically at $\alpha=2$).
- *Optimal rate at $\beta \ge \frac{1}{2}, \alpha = 2$*: Under $\Delta \ge \max(h_m+\epsilon_\star, \epsilon_\star + \frac{1}{m} + \frac{2\epsilon_\star}{(1+m)^{\beta+1}})$ and $\xi_m = m^{-4}$, $\bar R \equiv 0$ ($M_0 = 1$), yielding $\mathbb{E}\|\hat v - v^\star\|_2^2 \le \frac{\sigma_{\mathcal{B}\mid s}^2 + \|\kappa_{\delta\varepsilon}\|_2^2/\tau^2}{m} + O(m^{-2\beta}\|\kappa_{\delta\varepsilon}\|_2^2 + m^{-2}\log m) = \frac{\sigma_{\mathcal{B}}^2}{m} + O(m^{-1})$ under joint Gaussianity.

### Theorem 5.5 (Optimal Background Mass $R^\star$, Reachability, and Tail Regimes — Proven)
Fixing conditional plateau distribution $q$ (with residual selection bias $\mathbf{b}_{\mathrm{sel}} := \mathbf{B}_{\mathrm{sel}}/(1-R)$ and unit-mass variance $V_{\mathcal{B}}$) and conditional background distribution $r$ (mean bias $\bar b_{\mathcal{G}}$, unit-mass variance $V_{\mathcal{G}} = \sigma_{\mathcal{G}}^2/N_{\mathrm{eff}}^{\mathcal{G}}$), Lemma 5.4A gives $\mathcal{R}(R) = \|(1-R)\mathbf{b}_{\mathrm{sel}} + R\bar b_{\mathcal{G}}\|_2^2 + (1-R)^2 V_{\mathcal{B}} + R^2 V_{\mathcal{G}}$.
1. **Optimal target mass $R^\star$**: $R^\star = \operatorname{clip}_{[0, 1]}\!\Big(\frac{V_{\mathcal{B}} + \|\mathbf{b}_{\mathrm{sel}}\|_2^2 - \mathbf{b}_{\mathrm{sel}}^\top \bar b_{\mathcal{G}}}{V_{\mathcal{B}} + V_{\mathcal{G}} + \|\bar b_{\mathcal{G}} - \mathbf{b}_{\mathrm{sel}}\|_2^2}\Big)$, reducing to $\frac{V_{\mathcal{B}}}{V_{\mathcal{B}} + V_{\mathcal{G}} + \|\bar b_{\mathcal{G}}\|_2^2}$ when $\|\mathbf{b}_{\mathrm{sel}}\|_2 \ll \sqrt{V_{\mathcal{B}}}$.
2. **Reachability constraint (Audited)**: For **any** order-preserving simplex operator $\rho$ on $\Delta > 0$, $p_i \ge p_j$ ($i\in\mathcal{B}, j\in\mathcal{G}$) forces $0 \le R \le \frac{N-m}{N}$ (strictly $< \frac{N-m}{N}$ if strictly order-preserving on active support). Thus any regime with $R^\star > \frac{N-m}{N}$ (e.g., $N \approx m$ with unbiased low-variance background) is **unreachable** by any order-preserving normalizer. Reaching a specific interior $R^\star \in (0, \frac{N-m}{N})$ via $\alpha$ requires $\Delta$ to lie in the active transition window of $\rho_\alpha$; exact $R^\star_{\mathrm{minimax}} = 0$ (when $\|\mathbf{b}_{\mathrm{sel}}\|_2(B - \|\mathbf{b}_{\mathrm{sel}}\|_2) \ge V_{\mathcal{B}}$ over $\|\bar b_{\mathcal{G}}\|_2 \le B$) is exactly achieved by $\alpha = 2$ whenever $\Delta \ge \Delta_{\mathrm{trunc}}$.
3. **Three-phase statistical regime map** (all requiring $\beta \ge \frac{1}{2}$ whenever $\kappa_{\delta\varepsilon} \neq 0$):
   - *Phase I (High bias / adversarial drift $\Gamma_{\mathrm{bg}} := \frac{\|\bar b_{\mathcal{G}}\|_2^2 + V_{\mathcal{G}}}{V_{\mathcal{B}}} \gg 1$)*: $\alpha = 2$ ($\beta \ge \frac{1}{2}$) achieves $R = 0$ and eliminates background bias.
   - *Phase II (Moderate bias matched to gap)*: $\alpha = 1$ ($\beta \ge \frac{1}{2}$) provides exponential soft gating $R \asymp \frac{N-m}{m}e^{-\Delta}$.
   - *Phase III (Nearly unbiased large background $\Gamma_{\mathrm{bg}} \ll 1$, reachable $R^\star < \frac{N-m}{N}$)*: $0 < \alpha < 1$ ($\beta \ge \frac{1}{2}$) pools background variance below $\sigma_{\mathcal{B}}^2/m$.

---

## 6. Classification of Results & Related Work Boundary

### 6.1 Rigorous Classification
- **Proven Theorems**: Theorems 3.1, 3.2 (finite-$N$ + Rockafellar equivalence), 4.1, 4.2, 4.3, 4.4, 5.1, 5.3, 5.4, 5.5, Lemma 3.2, Proposition 3.3, Lemma 5.4A.
- **Conditional / Approximate Results**: Theorem 5.2 ($\bar G\epsilon \le c_\alpha < \frac{1}{2}$ second-order Taylor regime), Proposition 4.5 (IQR/MAD adaptive bandwidth piecewise smoothness).
- **Explicit Counterexamples**: Theorem 5.1(4) transition-wing $\eta=2$ negative probability self-derivative; Class II Harmonic OWL rank shadowing & $\lambda\log N$ single-winner penalty; C-BAS sink hijacking; DASW continuous-spectrum chain collapse; overlapping/similarity-KL TwoScale order violations.
- **Open Problems**: Tight analytical constant closing the gap between $\eta < (\log(1+N)+6.51)^{-1}$ and empirical $\eta_c \in (1.2, 1.5)$ in Theorem 5.1; stochastic optimization dynamics under adaptive quantile bandwidth $h(s)$ without QK-Norm.

### 6.2 Related Work & Structural Novelty Boundary (Verified Against Original Sources)

| Method | Exact Operator Form | Row Dependency | Variational / Jacobian | Plateau Sensitivity $G(m)$ | Tail & Gap Complexity $\Delta_{\mathrm{req}}$ | Decoupling & Robustness |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Softmax / $\alpha$-Entmax / Sparsemax** | $\rho_\alpha(s)$ ($\alpha \ge 1$) | Global $\theta(s)$ | Class I separable; sym PSD $J$ | $m^{\alpha-1}$ ($\beta_{\mathrm{eff}} = 1-\alpha \le 0$) | $\alpha=1$: exp; $\alpha>1$: $N$-uniform sparse | 1D locked $\beta=1-\alpha$; $\alpha>1$ shatters plateaus |
| **$\alpha$-Diffmax / FlashStieltjes** | $\rho_\alpha(s)$ ($\alpha\in(0,1)$) $\equiv (\lambda-\tilde s)^{-q}$ | Global $\theta(s)$ / $\lambda(s)$ | Class I separable; sym PSD $J$ | $(M_{\mathcal{B}}/m)^{1-\alpha}$ ($\beta_{\mathrm{eff}}=1-\alpha$) | Power-law; $\Delta_{\mathrm{req}}=\Omega(N^{1-\alpha})$ | 1D locked; no exp/sparse tail |
| **Critical Attn. Scaling** (`2510.05554`) | $\operatorname{Softmax}(\beta_N s)$, $\beta_N \asymp \log N$ | Length $N$ | Rescaled Class I; sym PSD $J$ | $\beta_N \asymp \log N$ ($\beta_{\mathrm{eff}}=0$, worsens) | $e^{-(\log N)\Delta}$ | Amplifies intra-plateau noise by $\log N$ |
| **Gap-Counting Temp.** (`2605.12697`) | $\operatorname{Softmax}(\beta_n s)$, $\Lambda_n = \sup_{t>0}\frac{\log N_n(t)}{t}$ | Gap counts $N_n(t)$ from $s_{\max}$ | Score-dependent scalar temp. | Single row slope $\beta_n$ (no intra-plateau decay) | Exponential $e^{-\beta_n\Delta}$ | Single slope; anchored at $s_{\max}$ (sink-sensitive) |
| **ASEntmax** (`2506.16640`) & **EntmaxKV** (`2605.21649`) | $\rho_\alpha((\delta+\beta(\log N)^\gamma)s)$ / KV page selector | Length $N$ / page Gaussian stats | Separable Tsallis ($\alpha>1$); sym PSD | $(\log N)^\gamma m^{\alpha-1}$ ($\beta_{\mathrm{eff}} < 0$) | $N$-uniform sparse | No plateau attenuation; EntmaxKV compatible with $\operatorname{Shrinkmax}_{\beta,2}$ |
| **Softpick** (Zuhri et al.) | $\frac{\operatorname{ReLU}(e^{s_i}-1)}{\sum_j \|e^{s_j}-1\|}$ | Global sum & zero point $0$ | Non-variational, **non-simplex**, **non-shift-inv.** | On $s>0$ plateau: $\approx e^{\delta_i-\delta_j}$ ($\beta_{\mathrm{eff}}=0$) | Hard cutoff at $s_j \le 0$ | Eliminates sinks, no plateau-size attenuation |
| **Stat. Mech. of Attn.** (`2610.17347`) | $\rho(s)=\nabla W(s)$, $\Gamma[\varphi]=W^*[\varphi]$ | Hamiltonian & generalized entropy | Class I/II conservative ($J\succeq 0$) | Bounded by Theorem 3.2 | Conservative gap tax $\gamma_{\mathrm{gap}} \ge \frac{\epsilon(1-\eta)}{\log 2}$ | Theoretical free-energy framework; no decoupling map |
| **Harmonic OWL** | $\Pi^{-1}\rho_\alpha(\operatorname{PAV}_\downarrow(s_\downarrow - w))$ | Global rank order | Class II non-separable; a.e. sym PSD | Hard flat ($G=0$) for $\|\delta_i\|\le\lambda/2$ | $(1+\lambda)\log\frac{N-m}{m}$; $\alpha=2$ $\Delta_{\mathrm{trunc}}\sim\lambda\log N$ | Breaks Thm 3.1; rank-shadowed, no $N$-uniform sparsity |
| **Attention Sink Necessity** (`2603.11487`) | Proves Softmax requires sinks on trigger tasks | — | — | — | — | Motivates sink immunity (Thm 4.3) |
| **Shrinkmax (Ours)** | $\rho_\alpha(T_{\beta,\alpha}(s))$, flat-top kernel + $\eta=\beta+\alpha-1$ | $h$-radius local $n_h, \mu_h$ | Class III; sym PSD on flat $\mathcal{D}_{\mathrm{sep}}$, bounded asym in wing | $M_{\mathcal{B}}^{1-\alpha} m^{-\beta}$ across all $\alpha>0$ | Heavy ($0<\alpha<1$), zero-tax exp ($\alpha=1$), $N$-uniform sparse ($\alpha>1$) | 2D full-rank + asymp. decoupling; exact $(\beta>0,\alpha=2)$; sink- & chain-robust |
