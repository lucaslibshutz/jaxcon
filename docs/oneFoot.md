### Overview

For the one-foot case, the calculation of the torques, and the constraints are the same, where the QP formulation is the main thing that differentiates the one foot case from the two foot case.

### QP Formulation: One Foot Balancing

We define the following adjoint transformation, ${}^G X_1$, as follows:

$$
\prescript{{}}{G[w]}{X} {}^{1[w]} = \prescript{{}}{G[w]}{X} {}^{L[w]} c_L(1-c_R) + \prescript{{}}{G[w]}{X} {}^{R[w]} c_R(1-c_L)
$$

Where $c_L, c_R$ are the contact statuses of each foot respectively.

From this, we then define the following QP:

$$
\begin{gather*}
\mathbf{f}^\star = \underset{\mathbf{f}}{\text{argmin}} \  \mathbf{f}^\top Q \mathbf{f} + \mathbf{f}^\top G \\\
\text{s.t.} \quad A _{ineq} \mathbf{f} < b _{ineq}
\end{gather*}
$$

Where the Hessian and gradient terms are defined as:

$$
\begin{gather*}
H = A_1^\top A_1 + \epsilon I \\\
G_1 = -A_1^\top (\dot{H}^\star - \mathbf{f}_g) \\\
\end{gather*}
$$

Where $\dot{H}^\star$ is the same as in the two-foot case, defined via angular and linear momentum components with a PID controller.