# Mathematical Analysis of 4th-Order FMM on Forward Symplectic Integrators (Chin 1997, Chin 2005, Rantala+ 2021)

This note gives a self-contained derivation and numerical test of whether — and under what exact conditions — a Fast Multipole Method (FMM, `src/gravity/fmm.cpp`) can be discretized on the 4th-order **Forward Symplectic Integrator (FSI)** and **Hierarchical Hamiltonian Splitting (`HHS-FSI`)** used in RUMI++ (`src/integrator/fsi_step.cpp`, `src/integrator/integrator.cpp`).

---

## 1. Literature Genealogy: Chin (1997) vs Chin (2005) vs Rantala et al. (2021)

Three distinct papers underlie "4th-order FSI" in collisional and collisionless $N$-body integration, and distinguishing them is essential when replacing exact $O(N^2)$ forces by an FMM:

1. **Chin (1997, *Phys. Lett. A* 226, 344; Suzuki 1995) — Forward Scheme `4A` via Modified Potential:**
   Any classical 4th-order composition of pure drifts $T(\mathbf{p}) = \sum_i \frac{|\mathbf{p}_i|^2}{2m_i}$ and pure kicks $U(\mathbf{x})$ requires at least one negative substep (Sheng 1989; Suzuki 1991; Goldman & Kaper 1996), which breaks irreversible sub-grid physics and amplifies adaptive-step round-off. Chin's scheme `4A` achieves strictly positive substeps
   $$\Phi_h = \varphi_{h/6}^F \circ \varphi_{h/2}^T \circ \varphi_{2h/3}^{\widetilde{F}} \circ \varphi_{h/2}^T \circ \varphi_{h/6}^F \tag{1}$$
   by absorbing the double Lie commutator $[U, [T, U]] = \sum_{j=1}^N m_j |\mathbf{a}_j(\mathbf{x})|^2$ into a **scalar modified potential** in the middle kick (`FSI_KICK = 1/6`, `FSI_DRIFT = 1/2`, `FSI_MOD_KICK = 2/3`, `GRAD_COEFF = 1/24` in `src/core/constants.h:22-27`):
   $$\widetilde{U}(\mathbf{x}) = U(\mathbf{x}) - \frac{h^2}{48}\sum_{j=1}^N m_j |\mathbf{a}_j(\mathbf{x})|^2, \qquad \widetilde{\mathbf{F}}_i^{\,\mathrm{pot}}(\mathbf{x}) = -\nabla_{\mathbf{x}_i}\widetilde{U}(\mathbf{x}) = m_i\mathbf{a}_i(\mathbf{x}) + \frac{h^2}{24}\nabla_{\mathbf{x}_i}\!\left(\frac{1}{2}\sum_{j=1}^N m_j |\mathbf{a}_j(\mathbf{x})|^2\right). \tag{2}$$
   Because every stage of (1)–(2) is the exact flow of a separable Hamiltonian ($T$, $U$, or $\widetilde{U}$), $\Phi_h$ is **strictly symplectic ($\mathrm{d}\Phi_h^T J\,\mathrm{d}\Phi_h = J$) to all orders in $h$**.

2. **Chin (2005, *Phys. Rev. E* 71, 016703) & Chin & Chen (2005, *Celest. Mech. Dyn. Astron.* 91, 301; following Rowlands 1991) — Off-Center ("Gradient-Free") Force Shift:**
   To avoid coding analytical Hessian/tidal-tensor derivatives of $U(\mathbf{x})$, Chin (2005) approximates the middle kick by evaluating the original force once more at **shifted positions**:
   $$\widetilde{\mathbf{a}}_i^{\,\mathrm{Chin}}(\mathbf{x}) = \mathbf{a}_i\!\left(\mathbf{x} + \frac{h^2}{24}\mathbf{a}(\mathbf{x})\right) = \mathbf{a}_i(\mathbf{x}) + \frac{h^2}{24}\sum_{j,\beta}\frac{\partial a_{i\alpha}}{\partial x_{j\beta}}\,a_{j\beta}(\mathbf{x})\,\mathbf{e}_\alpha + \mathcal{O}(h^4). \tag{3}$$
   As proved below (**Theorems 1 & 4**), (3) contracts $\mathbf{a}$ with the **forward** Jacobian $D\mathbf{a}$ rather than the transpose $(D\mathbf{F})^T$. That difference has two sharp consequences:
   - (3) remains **4th-order accurate even on non-conservative force fields** ($\nabla \times \mathbf{F} \neq \mathbf{0}$) where (2) drops to 2nd order;
   - (3) is **not strictly symplectic** even on an exact smooth potential, violating $M^T J M = J$ at $\mathcal{O}(h^5)$ per step whenever $H(\mathbf{x})\mathbf{M}^{-1}H(\tilde{\mathbf{x}}) \neq H(\tilde{\mathbf{x}})\mathbf{M}^{-1}H(\mathbf{x})$.

3. **Dehnen & Hernandez (2017, *MNRAS* 465, 1201) & Rantala, Naab & Springel (2021, *MNRAS* 502, 5546 — FROST) — Exact Pairwise Tidal Contraction & `HHS-FSI`:**
   FROST combines Chin (1997)'s exact potential-gradient formulation (2) — **not** the Chin (2005) shift — with Pelupessy et al. (2012)'s recursive **Hierarchical Hamiltonian Splitting**:
   - For Newtonian gravity, Rantala et al. (2021, Eqs. 28–30; `GradK` in `src/gravity/n2_kernels.h`) write (2) in manifestly antisymmetric pairwise form:
     $$m_i \mathbf{g}_i := \nabla_{\mathbf{x}_i}\!\left(\frac{1}{2}\sum_{j=1}^N m_j |\mathbf{a}_j|^2\right) = 2 G m_i \sum_{j \neq i} \frac{m_j}{r_{ij}^3}\left[\mathbf{a}_{ji} - \frac{3(\mathbf{r}_{ji}\cdot\mathbf{a}_{ji})}{r_{ij}^2}\mathbf{r}_{ji}\right], \qquad \mathbf{r}_{ji} = \mathbf{x}_j - \mathbf{x}_i,\ \mathbf{a}_{ji} = \mathbf{a}_j - \mathbf{a}_i, \tag{4}$$
     which is antisymmetric under $i \leftrightarrow j$ ($\sum_i m_i \mathbf{g}_i = \mathbf{0}$ to round-off) and strictly symplectic ($M^T J M = J$).
   - Under recursive `HHS-FSI` (`src/integrator/integrator.cpp`), the active set is partitioned at pivot step $\Delta t$ into Slow ($S$) and Fast ($F$) subsets, splitting $H = H_F + H_{S + SF}$ where $H_{S+SF} = T_S + U_{SS} + U_{SF}$ is integrated by 4A FSI over $\Delta t$ while $H_F$ sub-cycles over $\Delta t/2$. Note $H_{S+SF}$ contains **no kinetic term $T_F$** for the fast particles! Consequently, $[U_{SS}+U_{SF}, [T_S, U_{SS}+U_{SF}]]$ sums **only over slow masses $j \in S$** (`Rantala+ 2021` Eqs. 31–32; `cross_acceleration_and_gradient` in `src/integrator/distributed_forces.cpp`):
     $$\widetilde{U}_{S+SF} = U_{SS} + U_{SF} - \frac{h^2}{48}\sum_{j \in S} m_j \bigl|\mathbf{a}_{j,S} + \mathbf{a}_{j,SF}\bigr|^2. \tag{5}$$
     Notice how (5) kicks *both* $i \in S$ (via $\nabla_{\mathbf{x}_i}$ of $j \in S$) and $k \in F$ (via $\nabla_{\mathbf{x}_k}\mathbf{a}_{j,SF}$ for $j \in S$) so that Slow–Fast momentum conservation holds identically.

---

## 2. Four Exact Theorems on FMM + 4A FSI

Let $\mathcal{L}_T = \sum_{i,\alpha} \frac{p_{i\alpha}}{m_i}\partial_{x_{i\alpha}}$ and $\mathcal{L}_F = \sum_{i,\alpha} m_i a_{i\alpha}(\mathbf{x})\partial_{p_{i\alpha}}$ be the Liouville pullback operators of an arbitrary smooth position-only acceleration $\mathbf{a}(\mathbf{x})$.

### Theorem 1 — Exact BCH Commutator & Smooth $\mathcal{O}(h^4)$ Accuracy Without Conservativity
*On any open domain $\Omega \subset \mathbb{R}^{3N}$ where $\mathbf{a} \in C^4(\Omega)$ (away from tree/MAC switching surfaces), the Chin (2005) shifted kick (3) makes (1) globally 4th-order ($\mathcal{O}(h^5)$ local) for the ODE $\ddot{\mathbf{x}}_i = \mathbf{a}_i(\mathbf{x})$ **even if $\nabla \times \mathbf{F} \neq \mathbf{0}$**, whereas the transpose potential-gradient formula (2) incurs an $\mathcal{O}(h^3 \|\nabla \times \mathbf{F}\|)$ local defect when $\nabla \times \mathbf{F} \neq \mathbf{0}$.*

**Proof.**
1. Expanding $S(h) = e^{\frac{h}{6}B} e^{\frac{h}{2}A} e^{\frac{2h}{3}B} e^{\frac{h}{2}A} e^{\frac{h}{6}B}$ ($A = \mathcal{L}_T, B = \mathcal{L}_F$) through degree 3 in $(A, B)$:
   - Monomial $ABA$ has coefficient $\frac{1}{2}\cdot\frac{2}{3}\cdot\frac{1}{2} = \frac{1}{6}$, matching $e^{h(A+B)}$ identically; with $A^2B + ABA + BA^2 = \frac{1}{2}$, $[A,[A,B]]$ vanishes.
   - Monomial $BAB$ has coefficient $\frac{1}{6}\cdot\frac{1}{2}\cdot\frac{2}{3} + 2\left(\frac{1}{6}\cdot\frac{1}{2}\cdot\frac{1}{6}\right) + \frac{2}{3}\cdot\frac{1}{2}\cdot\frac{1}{6} = \frac{10}{72}$ vs $\frac{12}{72}$ in $e^{h(A+B)}$. Using $B^2A + BAB + AB^2 = \frac{1}{2}$ and $[B,[A,B]] = 2BAB - B^2A - AB^2$, time-symmetry $S(-h)=S(h)^{-1}$ gives
     $$S(h) = \exp\!\left(h(A + B) - \frac{h^3}{72}[B, [A, B]] + \mathcal{O}(h^5)\right). \tag{6}$$
2. Acting on any smooth observable $\psi(\mathbf{x}, \mathbf{p})$ without assuming $\partial_{j\beta} F_{i\alpha} = \partial_{i\alpha} F_{j\beta}$, mixed partials cancel in $[\mathcal{L}_T, \mathcal{L}_F]$:
   $$[\mathcal{L}_T, \mathcal{L}_F]\psi = \sum_{i,\alpha}\sum_{j,\beta} \frac{p_{j\beta}}{m_j} m_i \frac{\partial a_{i\alpha}}{\partial x_{j\beta}}\frac{\partial \psi}{\partial p_{i\alpha}} - \sum_{i,\alpha} a_{i\alpha}\frac{\partial \psi}{\partial x_{i\alpha}}.$$
   Applying $\mathcal{L}_F$ from left and right (using $\partial_{p} a(\mathbf{x}) = 0$ and $\partial_{p_{k\gamma}}(p_{j\beta}/m_j) = m_j^{-1}\delta_{jk}\delta_{\beta\gamma}$), all higher partials cancel and the two first-order contractions add:
   $$[\mathcal{L}_F, [\mathcal{L}_T, \mathcal{L}_F]]\psi = 2 \sum_{i,\alpha} m_i \left(\sum_{j,\beta}\frac{\partial a_{i\alpha}}{\partial x_{j\beta}} a_{j\beta}\right)\frac{\partial \psi}{\partial p_{i\alpha}}. \tag{7}$$
3. Replacing $\frac{2h}{3}\mathcal{L}_F$ in the middle stage by $\frac{2h}{3}\mathcal{L}_F + \frac{h^3}{72}[\mathcal{L}_F,[\mathcal{L}_T,\mathcal{L}_F]]$ yields $\widetilde{a}_{i\alpha} = a_{i\alpha} + \frac{h^2}{24}\sum_{j,\beta}(\partial_{x_{j\beta}} a_{i\alpha}) a_{j\beta} = a_{i\alpha}(\mathbf{x} + \frac{h^2}{24}\mathbf{a}(\mathbf{x})) + \mathcal{O}(h^4)$. Subtracting (2) gives
   $$\widetilde{a}_{i\alpha}^{\,\mathrm{Chin}} - \widetilde{a}_{i\alpha}^{\,\mathrm{pot}} = \frac{h^2}{24 m_i}\sum_{j,\beta}\left(\frac{\partial F_{i\alpha}}{\partial x_{j\beta}} - \frac{\partial F_{j\beta}}{\partial x_{i\alpha}}\right)a_{j\beta}, \tag{8}$$
   which vanishes iff $\nabla \times \mathbf{F} = \mathbf{0}$. Against exact $O(N^2)$ gravity with $\|\mathbf{a}^{\mathrm{FMM}} - \mathbf{a}^{\mathrm{exact}}\| \le \epsilon_{\mathrm{FMM}}(\theta,p)$, Alekseev–Gröbner bounds total smooth-region error by $\|\mathbf{x}_{\mathrm{num}}(T) - \mathbf{x}_{\mathrm{exact}}(T)\| \le C_1(T)h^4 + C_2(T)\epsilon_{\mathrm{FMM}}(\theta,p)$. $\blacksquare$

---

### Theorem 2 — Order Reduction Across Tree & MAC Switching Hypersurfaces $\Sigma$
*In `src/gravity/fmm.cpp:262-449`, $\mathbf{a}^{\mathrm{FMM}}(\mathbf{x})$ is smooth only on $\mathbb{R}^{3N}\setminus\Sigma$, with jump discontinuities $[\![\mathbf{a}^{\mathrm{FMM}}]\!]_\Sigma = \mathcal{O}(\theta^{p+1})$ across the bounding-box, Morton-octant, $r_{\max}$, and dual-tree MAC hypersurfaces*
$$\Sigma_{\mathrm{MAC}} = \bigl\{\mathbf{x}\in\mathbb{R}^{3N} : r_A(\mathbf{x}) + r_B(\mathbf{x}) = \theta\,|\mathbf{z}_A(\mathbf{x}) - \mathbf{z}_B(\mathbf{x})|\bigr\}. \tag{9}$$
*Along a trajectory crossing $\Sigma$ transversely $K$ times in $[0, T]$, the time-discretization error relative to the Carathéodory/Filippov solution $\mathbf{x}_{\mathrm{FMM}}(T)$ of $\ddot{\mathbf{x}} = \mathbf{a}^{\mathrm{FMM}}(\mathbf{x})$ reduces from $\mathcal{O}(h^4)$ to $\mathcal{O}(h^4 + K\,h\,\theta^{p+1})$, and energy undergoes a diffusive walk $\Delta E_{\mathrm{rms}} \sim \sqrt{K}\,\theta^{p+1}$.*

**Proof.**
Across a step $[t_n, t_{n+1}]$ containing a transverse crossing $t^* = t_n + \xi h$ ($\xi \in (0,1)$), $\mathbf{a}^{\mathrm{FMM}}(\mathbf{x}(t)) = \mathbf{a}^-(t) + H(t - t^*)[\![\mathbf{a}]\!](t)$ with $[\![\mathbf{a}]\!] = \mathcal{O}(\theta^{p+1})$. Exact integration weights $[\![\mathbf{a}]\!]$ by $(1 - \xi)h$, whereas 4A FSI assigns stage-summed weight $W(\xi)h$ ($W(\xi) \in \{0, \frac{1}{6}, \frac{5}{6}, 1\}$), leaving a single-step velocity defect $\delta\mathbf{v}_n = h(1 - \xi - W(\xi))[\![\mathbf{a}]\!] + \mathcal{O}(h^2) = \mathcal{O}(h\theta^{p+1})$. Moreover, if the tree is rebuilt at $\tilde{\mathbf{x}} = \mathbf{x}_{n+1/2} + \frac{h^2}{24}\mathbf{a}(\mathbf{x}_{n+1/2})$ (`fsi_step.cpp:226`) when $\mathbf{x}_{n+1/2}$ lies within $\mathcal{O}(h^2|\mathbf{a}|)$ of $\Sigma$, $\mathbf{a}(\tilde{\mathbf{x}}) - \mathbf{a}(\mathbf{x}_{n+1/2}) = [\![\mathbf{a}]\!] + \mathcal{O}(h^2)$ injects $\frac{2h}{3}[\![\mathbf{a}]\!]$ directly. Propagating $K$ crossings via the variational matrix gives $\mathcal{O}(K h \theta^{p+1})$. $\blacksquare$

---

### Theorem 3 — CoM-Centered FMM Conserves Momentum Yet Has $\nabla \times \mathbf{F} = \mathcal{O}(\theta^{p+1}) \neq \mathbf{0}$
*Fix the tree and MAC lists locally ($\mathbf{x} \notin \Sigma$). Let $U_{\mathrm{FMM}}^{(p)}(\mathbf{x})$ be the total-degree-$p$ truncated solid-harmonic interaction energy (`fmm.cpp:522`, `nn + k <= p`) expanded about cell centers of mass $\mathbf{z}_A(\mathbf{x}) = \frac{1}{M_A}\sum_{a\in A} m_a \mathbf{x}_a$. Then the L2P force $\mathbf{F}_i^{\mathrm{L2P}} = m_i G \nabla_{\mathbf{y}_i}\Phi\big|_{\mathbf{z}_A\text{ fixed}}$ (`fmm.cpp:601-617`) satisfies:*
1. **Exact total momentum conservation:** $\sum_{i=1}^N \mathbf{F}_i^{\mathrm{L2P}}(\mathbf{x}) \equiv \mathbf{0}$.
2. **Boundary-degree curl defect:** For each far pair $A \leftrightarrow B$ ($\mathbf{R} = \mathbf{z}_A - \mathbf{z}_B$, $\mathbf{y}_a = \mathbf{x}_a - \mathbf{z}_A$, $D^\gamma(\mathbf{R}) = \partial_{\mathbf{R}}^\gamma|\mathbf{R}|^{-1}$),
   $$-\nabla_{\mathbf{x}_i} U_{AB}^{(p)}(\mathbf{x}) - \mathbf{F}_{i,A\leftarrow B}^{\mathrm{L2P}}(\mathbf{x}) = \frac{m_i}{M_A}\,G\sum_{a\in A,\,b\in B} m_a m_b \sum_{|\alpha|+|\beta|=p}\frac{(-1)^{|\beta|}}{\alpha!\,\beta!}\,\mathbf{y}_a^\alpha \mathbf{y}_b^\beta\,\nabla_{\mathbf{R}} D^{\alpha+\beta}(\mathbf{R}) = \mathcal{O}\!\left(\frac{G m_i M_B}{|\mathbf{R}|^2}\theta^{p+1}\right) \neq \mathbf{0}. \tag{10}$$

**Proof.**
In multi-index form, $U_{AB}^{(p)}(\mathbf{x}) = -G\sum_{a\in A, b\in B} m_a m_b \sum_{|\alpha|+|\beta|\le p}\frac{(-1)^{|\beta|}}{\alpha!\beta!}\mathbf{y}_a^\alpha \mathbf{y}_b^\beta D^{\alpha+\beta}(\mathbf{R})$. Using $\frac{\partial \mathbf{y}_a}{\partial x_{i\gamma}} = (\delta_{ai} - \frac{m_i}{M_A})\mathbf{e}_\gamma$ and $\frac{\partial \mathbf{R}}{\partial x_{i\gamma}} = \frac{m_i}{M_A}\mathbf{e}_\gamma$ for $i \in A$, the $\delta_{ai}$ term produces $F_{i\gamma,A\leftarrow B}^{\mathrm{L2P}}$ while the $\frac{m_i}{M_A}$ chain-rule terms give
$$\frac{m_i}{M_A} G \sum_{a\in A,b\in B} m_a m_b \left[\sum_{|\alpha|+|\beta|\le p}\frac{(-1)^{|\beta|}}{\alpha!\beta!}\mathbf{y}_a^\alpha \mathbf{y}_b^\beta D^{\alpha+\beta+e_\gamma}(\mathbf{R}) - \sum_{\substack{|\alpha|+|\beta|\le p \\ \alpha_\gamma \ge 1}}\frac{(-1)^{|\beta|}}{(\alpha - e_\gamma)!\beta!}\mathbf{y}_a^{\alpha - e_\gamma}\mathbf{y}_b^\beta D^{\alpha+\beta}(\mathbf{R})\right].$$
Re-indexing $\alpha' = \alpha - e_\gamma$ maps the second sum onto $|\alpha'| + |\beta| \le p - 1$, cancelling every $|\alpha|+|\beta| \le p - 1$ term of the first sum identically and leaving only the outer shell $|\alpha|+|\beta| = p$, proving (10). Summing $F_{i\gamma,A\leftarrow B}^{\mathrm{L2P}}$ over $i \in A$ similarly shifts $|\alpha'|+|\beta| \le p - 1$, which is symmetric under $(A,\alpha',\mathbf{R}) \leftrightarrow (B,\beta',-\mathbf{R})$ with $D^{\alpha'+\beta+e_\gamma}(-\mathbf{R}) = (-1)^{|\alpha'|+|\beta|+1}D^{\alpha'+\beta+e_\gamma}(\mathbf{R})$, giving $\sum_{i\in A}\mathbf{F}_{i,A\leftarrow B}^{\mathrm{L2P}} + \sum_{j\in B}\mathbf{F}_{j,B\leftarrow A}^{\mathrm{L2P}} \equiv \mathbf{0}$. $\blacksquare$

---

### Theorem 4 — Necessary & Sufficient Conditions for Strict Symplecticity ($M^T J M = J$) and Shadow Hamiltonians
*An FMM-based 4A FSI map $\Phi_h$ is globally symplectic ($\mathrm{d}\Phi_h^T J\,\mathrm{d}\Phi_h = J$) and admits a 4th-order conserved shadow Hamiltonian $\widetilde{H}_h = H_{\mathrm{FMM}} + h^4 H_5 + \mathcal{O}(h^6)$ without secular energy drift if and only if:*
1. **Zero-curl force ($\mathbf{F} = -\nabla U_{\mathrm{FMM}}$):** Either expand multipoles about **fixed geometric cell centers** $\mathbf{c}_A$ ($\partial_{\mathbf{x}_i}\mathbf{c}_A \equiv \mathbf{0}$, so (10) vanishes identically), or add the 1-vector-per-cell correction (10) to each cell $A$.
2. **Exact modified-potential gradient (2) rather than Chin (2005)'s shift (3):** Even for an exact potential $U \in C^\infty$ with Hessian $H(\mathbf{x}) = \nabla^2 U(\mathbf{x})$, differentiating $\mathbf{F}_{\mathrm{Chin}}(\mathbf{x}) = -\nabla U(\mathbf{x} - \tau\mathbf{M}^{-1}\nabla U(\mathbf{x}))$ ($\tau = h^2/24$) gives
   $$\left(\frac{\partial \mathbf{F}_{\mathrm{Chin}}}{\partial \mathbf{x}}\right)^T - \frac{\partial \mathbf{F}_{\mathrm{Chin}}}{\partial \mathbf{x}} = \tau\bigl[H(\mathbf{x})\mathbf{M}^{-1}H(\tilde{\mathbf{x}}) - H(\tilde{\mathbf{x}})\mathbf{M}^{-1}H(\mathbf{x})\bigr] = \mathcal{O}(h^4) \neq 0, \tag{11}$$
   breaking symplecticity at $\mathcal{O}(h^5)$ per step, whereas Rantala et al. (2021)'s $-\nabla\widetilde{U}_{\mathrm{FMM}}$ has symmetric Jacobian $-\nabla^2\widetilde{U}_{\mathrm{FMM}}$ to all orders in $h$.
3. **$C^6$ spatial regularity ($U_{\mathrm{FMM}} \in C^6(\mathbb{R}^{3N})$):** Because $\widetilde{U}_{\mathrm{FMM}}$ contains $\nabla U_{\mathrm{FMM}}$ and controlling the $h^5$ BCH remainder requires 5 bounded derivatives of $\widetilde{U}_{\mathrm{FMM}}$, discontinuous Morton/MAC cuts ($C^{-1}$) must be replaced by smooth B-spline anterpolation of order $m \ge 7$ onto a fixed grid hierarchy + $C^6$ near/far windowing (multilevel summation / smooth PPPM; Skeel et al. 2002; Hardy 2006). $\blacksquare$

---

## 3. Theorem 5 — Constructive Rantala (2021) Analytical FSI Gradient for FMM (`FSI` and `HHS-FSI`)

Can Rantala et al. (2021)'s exact analytical gradient (4)–(5) be evaluated directly in FMM *without* Chin (2005)'s finite-difference shift (eliminating both mid-kick MAC switches and the $\mathcal{O}(h^5)$ symplecticity defect (11))? **Yes — via a frozen-tree dipole-source pass + Pass 1's existing local expansion $L_c$:**

**Claim.** *Fix geometric cell centers $\mathbf{c}_A$ and freeze the tree and MAC lists built at $\mathbf{x}$. Let Pass 1 compute $\mathbf{a}_i = \mathbf{a}_i^{\mathrm{FMM}}(\mathbf{x})$ and retain each leaf's local solid-harmonic coefficients $L_c$. Then the exact gradient $\mathbf{g}_i = \frac{1}{m_i}\nabla_{\mathbf{x}_i}\!\left(\frac{1}{2}\sum_{j\in S} m_j |\mathbf{a}_j|^2\right)$ (covering both single-level FSI with $S = \{1,\dots,N\}$ and Rantala+ 2021 `HHS-FSI` (5) with $S \subset \{1,\dots,N\}$, $i \in S \cup F$) decomposes identically as:*
$$g_{i\alpha} = \underbrace{\frac{\partial}{\partial x_{i\alpha}}\Phi_{\mathrm{dip}}(\mathbf{x}_i)}_{\text{Pass 2: dipole P2M }(\mathbf{d}_j = m_j\mathbf{a}_j\mathbf{1}_{j\in S})\to\text{M2L}\to\text{L2P}} \;+\; \underbrace{\mathbf{1}_{i\in S}\sum_{\beta=1}^3 \left(\frac{\partial a_{i\beta}^{\mathrm{self}\leftarrow S\cup F}}{\partial y_{i\alpha}}\right) a_{i\beta}}_{\text{Pass 1 }L_c\text{ Hessian contraction }(Y_{k-2})\text{ + near-field P2P}}. \tag{12}$$

**Proof.**
Separate $j \neq i$ and $j = i$ in $\frac{1}{m_i}\sum_{j\in S} m_j \sum_\beta \frac{\partial a_{j\beta}}{\partial x_{i\alpha}} a_{j\beta}$:
1. **Off-diagonal $j \neq i$ ($j \in S$):** Since cell centers $\mathbf{c}_A$ are fixed, $U_{\mathrm{FMM}}(\mathbf{x}) = \sum_{j<k} m_j m_k \psi_{\mathrm{FMM}}(\mathbf{x}_j, \mathbf{x}_k)$ is symmetric, so $m_j \frac{\partial a_{j\beta}}{\partial x_{i\alpha}} = -m_i \frac{\partial^2 \psi_{\mathrm{FMM}}(\mathbf{x}_i,\mathbf{x}_j)}{\partial x_{i\alpha}\partial x_{j\beta}}\,m_j$. Summing against $a_{j\beta}$ for $j \in S$ equals $+G\partial_{y_{i\alpha}}\Phi_{\mathrm{dip}}(\mathbf{c}_A + \mathbf{y}_i)$ where $\Phi_{\mathrm{dip}}$ is the FMM potential generated on the **identical order-$p$ tree and MAC lists** by point dipoles $\mathbf{d}_j = m_j \mathbf{a}_j$ ($j \in S$, $\mathbf{d}_j = \mathbf{0}$ for $j \notin S$), seeded in P2M by $M_{\mathrm{dip},n}^m(c) = \sum_{j\in c\cap S} (\mathbf{d}_j\cdot\nabla_{\mathbf{y}_j})\overline{Y_n^m(\mathbf{y}_j)}$ ($1 \le n \le p$: because $\nabla_{\mathbf{y}_j}\overline{Y_n^m}$ has degree $n - 1$, total-degree-$p$ M2L `nn + k <= p` reproduces $\partial_{x_{i\alpha}}\partial_{x_{j\beta}}\psi_{\mathrm{FMM}}^{(p)}$ *identically* at the same order $p$!).
2. **Diagonal $j = i$ (present iff $i \in S$):** $\frac{\partial a_{i\beta}}{\partial x_{i\alpha}}\big|_{\mathbf{x}_{k\neq i}\text{ fixed}} = G \frac{\partial^2 \Phi_c(\mathbf{c}_A + \mathbf{y}_i)}{\partial y_{i\alpha}\partial y_{i\beta}} + \frac{\partial a_{i\beta}^{\mathrm{P2P}}}{\partial x_{i\alpha}}$, whose far-field part is read directly off Pass 1's already-computed leaf expansion $L_c$ (`kk = 2..p` via second derivatives of $Y_k^l(\mathbf{y}_i)$) with **zero extra M2L work**, while the near-field P2P loop accumulates Rantala et al. (2021)'s exact kernel `GradK` (4). $\blacksquare$

---

## 4. Numerical Verification Summary ($N = 128$ Softened Plummer Sphere, $\epsilon = 0.05$)

Measured directly against `src/gravity/fmm.cpp` + 4A FSI (`T = 0.16`, reference: 256-step exact $O(N^2)$ FSI):

1. **Theorem 3 Curl Asymmetry Inside a Fixed Tree (`473` M2L pairs, `0` tree/MAC flips, central FD $h_{\mathrm{fd}} = 10^{-6}$):**
   $$\|m_i \partial_{x_{j\beta}} a_{i\alpha} - m_j \partial_{x_{i\alpha}} a_{j\beta}\|_F / \|m_i \partial_{x_{j\beta}} a_{i\alpha}\|_F = \begin{cases} 5.90\times 10^{-2} & (p=3),\\ 2.55\times 10^{-2} & (p=7),\\ 7.66\times 10^{-3} & (p=10),\\ 9.87\times 10^{-4} & (p=13),\end{cases}$$
   confirming the non-zero $\mathcal{O}(\theta^{p+1})$ CoM chain-rule curl defect while linear momentum holds to $\sim 10^{-16}$.
2. **Theorem 2 Switching Jumps:** Over 200 micro-drifts ($\delta\lambda = 10^{-4}$), `fmm.cpp` crosses $\Sigma$ 5 times with step-function jumps $\max |\Delta\mathbf{a}|/|\mathbf{a}| = 2.18\times 10^{-3}$ ($p=6, \theta=0.5$).
3. **Theorem 1 Smooth $\mathcal{O}(\Delta t^4)$ vs $\epsilon_{\mathrm{FMM}}$ Floor:**
   - At $(p = 12, \theta = 0.40)$ ($\epsilon_{\mathrm{FMM}} = 4.49\times 10^{-7}$), `FMM_FSI` tracks exact $O(N^2)$ FSI across four halvings $\Delta t = 0.16 \to 0.02$ (`3.33e-5 -> 1.51e-6 -> 8.76e-8 -> 5.29e-9`, $16\times$ per halving = $\Delta t^4$), beating 2nd-order `FMM_KDK` at $\Delta t = 0.02$ (`6.58e-6`) by **$1{,}245\times$** in position error before saturating at $8.7\times 10^{-10} \sim \frac{1}{2}T^2\epsilon_{\mathrm{FMM}}$.
   - At $(p = 6, \theta = 0.50)$ ($\epsilon_{\mathrm{FMM}} = 6.89\times 10^{-4}$), `FMM_FSI` drops $16\times$ on the first halving and then saturates at the exact same spatial FMM limit $1.75\times 10^{-6}$ approached by `FMM_KDK` (`1.77\times 10^{-6}` at $\Delta t = 0.0025$), confirming Theorem 1 & Theorem 2.
4. **Implemented Production Conservative + Rantala-FSI Gradient FMM (`src/gravity/fmm.cpp`, `src/integrator/fsi_step.cpp`, `tests/fmm_test.cpp`):**
   - **Theorem 4.1 (`FmmParams::geometric_centers = true` default):** Coarse power-of-2 snapped root box (`q_box`, `fmm.cpp:295-308`) + fixed octant box centers (`fmm.cpp:403-418`) reduce curl asymmetry $\|m_i\partial_{x_{j\beta}}a_{i\alpha} - m_j\partial_{x_{i\alpha}}a_{j\beta}\| / \|m\partial a\|$ at $(p=4, \theta=0.6)$ from `1.15e-2` (CoM) to `2.06e-9` (central-FD round-off floor at $h_{\mathrm{fd}} = 10^{-6}$) while preserving linear momentum to `~1e-17`.
   - **Theorem 5 (`fmm_accelerations_and_gradient`, `fmm.cpp:693-808`):** Single frozen-tree evaluation matches central finite differences of $\frac{1}{m_i}\nabla_{\mathbf{x}_i}(\frac{1}{2}\sum_{j\in S} m_j |\mathbf{a}_j^{\mathrm{FMM}}|^2)$ to `1.27e-7` (`slow_count = -1`, flat FSI) and `4.79e-8` (`slow_count = N/2`, Rantala+ 2021 Slow–Fast `HHS-FSI`) with spline softening + subsystem exclusion active, conserves gradient momentum $\sum_i m_i \mathbf{g}_i = \mathbf{0}$ to `2.7e-17`, converges spectrally to `1.28e-8` global $L_2$ (`1.33e-6` median) vs exact $O(N^2)$ `GradK` at $(p=12, \theta=0.5)$, and achieves `max|dE/E| = 9.82e-13`, `rms|x_fmm - x_direct| = 4.56e-14`, and $\Delta t$ slope `4.068` on `fmm_fsi` (`3/3 = 100%` mutation-gated).
   - **`cofactor` verbatim AD check (`.cofactor/checks/fmm_fsi/`):** Extracts all 10 production blocks verbatim from `src/core/constants.h` and `src/gravity/fmm.cpp` via `spec.py` and checks 9 AD/conservation/symplecticity rows against `bars.txt` (`clean`: **9/9 PASS** at `3.7e-16 .. 2.86e-15`, including the $96\times 96$ canonical symplectic Jacobian $D\Phi^T J_m D\Phi = J_m$; `planted_com_bug`: **FAIL** on conservative curl `4.42e-6`; `planted_grad_bug`: **FAIL** at `2.46e-4`; `planted_chin_shift_bug`: **FAIL** on $D\Phi^T J_m D\Phi$ at `2.26e-5`).
   - **Randomized domain rotations & octave shifts (`FMM_GRID_ROTATIONS = M`, cf. Barnes 2026 `arXiv:2602.06295`):** Averages $M \ge 1$ Haar-$SO(3)$ rotated, octave-scaled, origin-shifted conservative trees (with Pass-2 Jacobians contracted against $\mathbf{Q}_m\overline{\mathbf{a}}$, `max_rel_fd = 4.43e-8`, `dP_g = 1.01e-16`), cutting $N=1024$ spurious grid torque **`6.9x`** (`2.00e-6 -> 2.89e-7` at $M=8$) while keeping $\sum m_i\overline{\mathbf{a}}_i = \mathbf{0}$ to `5.4e-18`.
