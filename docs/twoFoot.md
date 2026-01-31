## Momentum Controller Overview

### Equality Constraints

#### Computing Individual Contacts

For each contact:

$\mathbf{r}_i = {}^W\mathbf{p}_i - {}^W\mathbf{p}_C$

Then transform it into a skew symmetric operator:

$$
[\mathbf{r}_i \times] = S(\mathbf{r}_i)
$$

Where $S(x)\in\mathbb{R}^{3\times 3}$ is such that $S(x)y=x\times y$ with $\times$ as the cross operator in $\mathbb{R}^3$.

Extract the adjoint transform (translational) for each contact:

$$
\prescript{{}}{G[w]}{X} {}^{i[w]} = \begin{bmatrix} I_3 & 0_{3\times 3} \\\ S(\mathbf{r}_i) & I_3 \end{bmatrix}
$$

---

Then, ${}^G X_i$ is then added to the $A_{eq}$ matrix, which will represent all of the equality constraints for the QP solver later in the pipeline. This $A_{eq}$ matrix is created via a parallel computation across all of the contacts, such that for the two feet of the robot:

$$
A_{eq} = \begin{bmatrix} \prescript{{}}{G[w]}{X} {}^{L[w]} & \prescript{{}}{G[w]}{X} {}^{R[w]} \end{bmatrix}
$$

#### Computing right hand side of equality constraints

The goal of these equality constraints is to enforce the general equation:

$$
A_{eq}\mathbf{f} = \dot{H}^\star - \mathbf{f}_g
$$

Where $b_{eq}$ will the right hand side of the equation above. The equation comes from Newton's second law on the robot's center of mass, with a force balance of the wrenches on the feet and the gravity force acting on the center of mass equal to the rate of change of the momentum of the robot.

We formulate $\dot{H}^\star$ as the following:

$$
\dot{H}^\star = \begin{bmatrix} \dot{H} _L^\star \\\ \dot{H} _\omega^\star \end{bmatrix}
$$

Where $\dot{H} _L^\star$ and $\dot{H} _\omega^\star$ are the desired linear and angular momentum computed via PI control, respectively.

The computation is below:

$$
\begin{gather*}
\dot{H} _L^\star = \ddot{p} _{COM}^{des} - \text{diag}(K _{P(L)})(p _{COM} - p _{COM}^{des}) - \text{diag}(K _{D(L)}) \left( \frac{H_L}{m} - \dot{p} _{COM}^{des} \right) \\\
\dot{H} _\omega^\star = - \text{diag}(K _{P(\omega)}) H _\omega - \text{diag}(K _{I(\omega)}) I _{\tilde{H _\omega}} \\\
\end{gather*}
$$

Where $I _{\tilde{H}}=-M_b J _b^{-1} J _s \in \mathbb{R}^6$, and the rows corresponding to angular momentum are the last three of $I _{\tilde{H}}$.

For solving for the wrenches via this formulation, we use the Moore-Penrose pseudoinverse:

$$
\mathbf{f}^\star = A^\dagger (\dot{H}^\star - \mathbf{f}_g) + N_A\mathbf{f}_0
$$

Where $N_A$ is the null space projector of $A$, defined as $N_A = I - A^\dagger A$.

The equation above is rewritten in order to formulate the proper QP matrices and torque inputs as described below.

### Computing Controller Torques

From [1], the controller torque is defined as:

$$
\tau = \Lambda^\dagger(JM^{-1}(h-J^\top f)-\dot{J}\nu)+N _\Lambda \tau_0
$$

where $\Lambda=JM^{-1}B$, with $J$ as the contact jacobian, $M$ as the mass inertia matrix, and $B$ as the torque selector matrix.

For the purposes of simulation, the computation of torques is split as follows:

$$
\tau = \tau _\sigma \mathbf{f} + \tau _\text{model}
$$

Where $\mathbf{f}$ is the wrench output from the QP whose structure will be described below.

Thus, the computation of $\tau _\sigma$ and $\tau _\text{model}$ is as follows:

$$
\begin{gather*}
\tau _\sigma = -\Lambda^{\dagger}JM^{-1}J^\top + N _\Lambda \tau _{0,\sigma} \\\
\tau _\text{model} = \Lambda^{\dagger}(JM^{-1}h - \dot{J}\nu) + N _\Lambda \tau _{0,\text{model}}
\end{gather*}
$$


Furthermore, as suggested by the literature, the initial torques for each of these (at each time step) are computed as follows:

$$
\begin{gather*}
u_0 = -K_P(s-s _{des}) - K_D(\dot{s}-\dot{s} _{des}) \\\
\tau _{0,\text{model}} = h_s - M _{bs}^\top M _{b}^{-1} h_b + \bar{M} u_0 \\\
\tau _{0,\sigma} = -J_s^\top + M _{bs}^\top M _{b}^{-1} J_b^\top
\end{gather*}
$$

This is following the partitioning of the mass matrix as:

$$
M = \begin{bmatrix} M_b & M _{bs} \\\ M _{bs}^\top & M_s \end{bmatrix}
$$

And with $\bar{M} \triangleq M _{s} - M _{bs}^\top M _{b}^{-1} M _{bs} $.

### Inequality Constraints

##### **1. Ensuring normal force is strictly positive**

Equation form:

$$
\begin{gather*}
-\mathbf{f}_z \leq \mathbf{f} _{z,min} \\\
\mathbf{f} _{z,min} > 0 \\\
\end{gather*}
$$

Matrix form:

$$
\begin{gather*}
A_1 = \begin{bmatrix} 0 & 0 & -1 & 0 & 0 & 0 \end{bmatrix} \\\
b_1 = -\mathbf{f} _{z,min} \\\
\end{gather*}
$$

##### **2. Friction Cone Constraint**

Equation Form:

$$
\begin{gather*}
\mathbf{f}_x \leq \mu_s\mathbf{f}_z \\\
-\mathbf{f}_x \leq \mu_s\mathbf{f}_z \\\
\mathbf{f}_y \leq \mu_s\mathbf{f}_z \\\
-\mathbf{f}_y \leq \mu_s\mathbf{f}_z \\\
\end{gather*}
$$

Matrix Form:

$$
\begin{gather*}
A_2 =
\begin{bmatrix}
1 & 0 & -\mu_s & 0 & 0 & 0 \\\
-1 & 0 & -\mu_s & 0 & 0 & 0 \\\
0 & 1 & -\mu_s & 0 & 0 & 0 \\\
0 & -1 & -\mu_s & 0 & 0 & 0
\end{bmatrix} \\\
b_2 = \begin{bmatrix} 0 \\\ 0 \\\ 0 \\\ 0 \end{bmatrix} \\\
\end{gather*}
$$

##### **3. Center of Pressure Box Constraints**

Equation Form:

$$
\begin{gather*}
-x _{-}\mathbf{f}_z \leq M_y \leq x _{+}\mathbf{f}_z \\\
-y _{-}\mathbf{f}_z \leq M_x \leq y _{+}\mathbf{f}_z  \\\
\end{gather*}
$$

Matrix Form:

$$
\begin{gather*}
A_3 =
\begin{bmatrix}
0 & 0 & -x _{-} & 0 & -1 & 0 \\\
0 & 0 & -x _{+} & 0 & 1 & 0 \\\
0 & 0 & -y _{-} & -1 & 0 & 0 \\\
0 & 0 & -y _{+} & 1 & 0 & 0
\end{bmatrix} \\\
b_3 = \begin{bmatrix} 0 \\\ 0 \\\ 0 \\\ 0 \end{bmatrix} \\\
\end{gather*}
$$

##### **4. Torsional Limits**

Equation Form:

$$
\begin{gather*}
M_z \leq \mu_t\mathbf{f}_z \\\
-M_z \leq \mu_t\mathbf{f}_z
\end{gather*}
$$

Matrix Form:

$$
\begin{gather*}
A_4 = 
\begin{bmatrix}
0 & 0 & -\mu_t & 0 & 0 & -1 \\\
0 & 0 & -\mu_t & 0 & 0 & 1
\end{bmatrix} \\\
b_4 = \begin{bmatrix} 0 \\\ 0 \end{bmatrix} \\\
\end{gather*}
$$

#### Concatenating Constraints

Finally, the inequality matrices passed back to the main control loop are as follows:

$$
A _{ineq} = \begin{bmatrix} A_1 \\\ A_2 \\\ A_3 \\\ A_4 \end{bmatrix}, \quad b _{ineq} = \begin{bmatrix} b_1 \\\ b_2 \\\ b_3 \\\ b_4 \end{bmatrix}
$$

with $A _{i}\mathbf{f} \leq b _{i}$, which can be done for each contact point.

**NOTE**: These inequality constraints are defined with respect to <u>a general foot contact</u> in the **world frame**, and are <u>not</u> oriented properly.

### Transforming Local Inequality Constraints to Global Task Space

As the contact and base wrenches operate from the same point, we use the transformation ${}^i X_W$ as follows:

$$
\prescript{{}}{i}{X} {}^{W}= \begin{bmatrix} ({}^W R_i)^\top & 0 _{3\times 3} \\\ 0 _{3\times 3} & ({}^W R_i)^\top \end{bmatrix}
$$

And as the inequalities are row vectors and not column vectors (that must act on a local wrench $\mathbf{f}_i$), the transformation is computed as:

$$
A _\text{global} = A _\text{local} \ \prescript{{}}{i}{X} {}^{W}
$$

And because this is a linear homogeneous transformation, we have $b _\text{global} = b _\text{local}$.

## QP Formulation: Two Foot Balancing

With the equality and inequality constraints created, we now formulate the following QP to be solved:

$$
\underset{\mathbf{f}_0}{\min} \frac{1}{2}\lVert \tau _{res}(\mathbf{f}) \rVert^2
$$

Defining the residual torque comes from merging the pseudoinverse solution for $\mathbf{f}^\star$ with the initial splitting of torques $\tau = \tau _\sigma \mathbf{f} + \tau _{m}$:

$$
\tau _{res} = \tau _\sigma A^\dagger (\dot{H}^\star - \mathbf{f}_g) + \tau _\sigma N_A \mathbf{f}_0 + \tau_m
$$

Where the $\tau _\sigma$ terms are essentially just multiplying the substitution of $\mathbf{f}^\star$.

From this, we formulate the following QP:

$$
\begin{gather*}
\mathbf{f}^\star = \underset{\mathbf{f}_0}{\min} \frac{1}{2}\mathbf{f}_0^\top Q\mathbf{f}_0 +\mathbf{f}_0^\top G \\\
\text{s.t.} \ \ A _{eq}\mathbf{f}_0 = b _{eq}, \\\
A _{ineq}\mathbf{f}_0 \leq b _{ineq}
\end{gather*}
$$

By squaring the $\tau$ equation above, we get the following Hessian and gradient formulas:

$$
\begin{gather*}
Q = (\tau _\sigma N_A)^\top (\tau _\sigma N_A) +\epsilon I \\\
G = (\tau _\sigma N_A)^\top (\tau _\sigma A^\dagger (\dot{H}^\star - \mathbf{f}_g) + \tau _m)
\end{gather*}
$$

This optimal wrench $\mathbf{f}^\star$ is then passed into the original $\tau _{res}$ function and is input into the `js.model.step` function for a new `JaxSimModelData` object, which advances the simulation.
