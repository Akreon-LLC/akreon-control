# Double-integrator MPC

A constrained linear MPC example following the finite-horizon formulation in
[Borrelli, Bemporad, and Morari](https://sites.google.com/berkeley.edu/mpc-lab/mpc-course-material).
Native H2 synthesis supplies the gain for the terminal cost. `Akreon::Convex`
solves the condensed QP at each update.

## Model and horizon

[main.cpp](main.cpp) regulates a double integrator from $[4\,\mathrm{m}, 0\,\mathrm{m/s}]^\top$
to the origin. Each solve predicts $N=20$ samples at $\Delta t=0.2$ seconds
per sample, covering the next four seconds.

At sample $t$, write $x_k=x_{k\mid t}=[p_k,v_k]^\top$ for predicted position
and velocity and $u_k=u_{k\mid t}$ for acceleration. With acceleration held
constant over each sample, `control::c2d_zoh` gives

$$
A=\begin{bmatrix}1 & \Delta t \\ 0 & 1\end{bmatrix}
 =\begin{bmatrix}1 & 0.2 \\ 0 & 1\end{bmatrix},
\qquad
B=\begin{bmatrix}\Delta t^2/2 \\ \Delta t\end{bmatrix}
 =\begin{bmatrix}0.02 \\ 0.2\end{bmatrix}.
$$

Starting from the measured state $x(t)$, solve

$$
\begin{aligned}
\min_{U}\quad &
  \sum_{k=0}^{N-1}\left(x_k^\top Qx_k+Ru_k^2\right)+x_N^\top Px_N \\
\text{subject to}\quad &
  x_0=x(t), \\
& x_{k+1}=Ax_k+Bu_k, \\
& |u_k|\le 1,\quad |v_{k+1}|\le 2,
  \qquad k=0,\ldots,N-1.
\end{aligned}
$$

The stage weights are $Q=\operatorname{diag}(1,0.1)$ and $R=0.1$.
The acceleration limit is $1\,\mathrm{m/s^2}$ and the velocity limit is
$2\,\mathrm{m/s}$. The velocity bounds include the terminal state $x_N$.

### H2 terminal cost

`terminal_cost` in [mpc.hpp](mpc.hpp) synthesizes continuous-time $H_2$
feedback $u=Kx$ with performance output
$\begin{bmatrix}\sqrt{Q}x\\\sqrt{R}u\end{bmatrix}$. It then evaluates the
infinite-horizon cost of that unconstrained policy on the sampled plant.

$$
A_c=A+BK,\qquad
P=A_c^\top P A_c+Q+K^\top RK.
$$

The example solves this discrete Lyapunov equation by iteration from $P=0$.
It checks that the largest absolute entrywise change falls below $10^{-10}$
and verifies positive definiteness by Cholesky factorization. There is no
terminal set constraint.

## Condensed formulation

`Horizon` in [mpc.hpp](mpc.hpp) expands the dynamics recursively to express
all predicted states in terms of the current state and the input plan.

$$
\underbrace{\begin{bmatrix}x_1\\x_2\\\vdots\\x_N\end{bmatrix}}_{X}
=
\underbrace{\begin{bmatrix}A\\A^2\\\vdots\\A^N\end{bmatrix}}_{S_x}x_0
+
\underbrace{\begin{bmatrix}
B & 0 & \cdots & 0\\
AB & B & \cdots & 0\\
\vdots & \vdots & \ddots & \vdots\\
A^{N-1}B & A^{N-2}B & \cdots & B
\end{bmatrix}}_{S_u}
\underbrace{\begin{bmatrix}u_0\\u_1\\\vdots\\u_{N-1}\end{bmatrix}}_{U}.
$$

Each block row of $S_u$ starts with the reachability matrix
$[A^{k-1}B,\ldots,AB,B]$ for step $k$, with inputs in chronological order.
For this double integrator, Cayley–Hamilton gives $A^2B=2AB-B$, so $B$ and
$AB$ span all reachable directions. Input timing still matters for the
intermediate states, constraints, and cost.

Since $X$ starts at $x_1$, the first $N-1$ blocks of $W$ weight intermediate
states and the last block weights $x_N$. Substituting $X=S_xx_0+S_uU$ into
the cost and dropping terms independent of $U$ gives

$$
\begin{aligned}
W &= \operatorname{blockdiag}(\underbrace{Q,\ldots,Q}_{N-1},P),\\
H &= 2(S_u^\top W S_u+RI_N),\\
F &= 2S_u^\top W S_x.
\end{aligned}
$$

Let $C_v=I_N\otimes[0\;\;1]$ select the velocity rows and let
$d=C_vS_xx_0$ be the predicted velocities under zero acceleration.
The first two blocks below bound acceleration and the last two bound
velocity. Here $\mathbf{1}_N$ is a vector of $N$ ones.

$$
G=\begin{bmatrix}I_N\\-I_N\\C_vS_u\\-C_vS_u\end{bmatrix},
\qquad
b(x_0)=\begin{bmatrix}
\mathbf{1}_N\\\mathbf{1}_N\\2\mathbf{1}_N-d\\2\mathbf{1}_N+d
\end{bmatrix}.
$$

### QP at each sample

`Horizon::problem` uses `Polyhedron` and `make_quad_form` to build a QP
with 20 input variables and 80 scalar inequalities.

$$
\boxed{
\begin{aligned}
U_t^\star = \underset{U\in\mathbb{R}^{20}}{\arg\min}\quad
& 0.01\left(\tfrac12 U^\top H U+(Fx_0)^\top U\right)\\
\text{subject to}\quad & GU\le b(x_0).
\end{aligned}
}
$$

Only $Fx_0$ and $b(x_0)$ change with the measured state. The positive
objective scale improves conic conditioning and leaves the minimizer
unchanged. The solver allows 128 iterations with `Delta = 10` and default
`1e-5` tolerances.

## Receding horizon control

[main.cpp](main.cpp) applies only the first optimized input and advances
the plant by one sample.

$$
u(t)=u_{0\mid t}^\star,\qquad x(t+1)=Ax(t)+Bu(t).
$$

The first solve starts cold. For each subsequent solve, `Horizon::warm_start`
shifts the remaining 19 inputs forward and appends zero acceleration.

$$
U_{t+1}^{(0)}=
\begin{bmatrix}
u_{1\mid t}^\star & \cdots & u_{19\mid t}^\star & 0
\end{bmatrix}^\top.
$$

Zero acceleration preserves the predicted terminal velocity. The warm start
rebuilds the cost lifts and interior primal and dual cone seeds from this
plan. All 20 inputs remain free to change in the next solve. The example
runs 60 updates (12 seconds).

## Run

Build using the [native example commands](https://github.com/Akreon-LLC/akreon-control#build-and-run-native-examples), then run from `akreon-control`:

```sh
build/examples/examples/mpc/mpc_double_integrator
```

Edit the configuration, initial state, and horizon in `main.cpp`. The executable
prints `K`, `P`, final state, peak input/velocity, and iteration counts. It checks
solver success, predicted bounds, condensed predictions against direct plant
propagation, and final regulation. The default run reaches position and velocity
below `1e-5`.
