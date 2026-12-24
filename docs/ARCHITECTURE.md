# Akreon Control Architecture

Akreon Control turns state-space models into feedback and observer gains.
Control defines plant semantics, synthesis constraints, and gain recovery.
Akreon Convex assembles and solves the conic problem. Akreon Linalg supplies
fixed-size matrices, factorizations, and matrix functions. Control has no
dependency on Dynamics.

## Header dependencies

An arrow points from a header group to a group it includes directly. Feedback
and estimation share model contracts and gain recovery. Both can use these
primitives independently.

![Feedback and observers share plant models and gain recovery](images/architecture.svg)

[Open the full header graph](headers.svg) to trace individual files under
`include/akreon/control/`, including the umbrella `control.hpp`. Each focused
view shows direct includes among the selected headers. External dependencies,
bindings, and examples are outside the graph.

## Models and time domains

[`StateSpace`](https://github.com/Akreon-LLC/akreon-control/blob/main/include/akreon/control/model/state_space.hpp)
encodes the time domain and matrix dimensions in its type. The same matrix
shapes can represent two different update laws.

| Model | State equation | Output equation |
| --- | --- | --- |
| Continuous | ẋ = Ax + Bu | y = Cx + Du |
| Discrete | xₖ₊₁ = Axₖ + Buₖ | yₖ = Cxₖ + Duₖ |

![State-space and plant model contracts with zero-order-hold conversion](images/models.svg)

[`c2d_zoh`](https://github.com/Akreon-LLC/akreon-control/blob/main/include/akreon/control/model/discretization.hpp)
holds the input constant for one sample. It computes the discrete A and B
from an augmented matrix exponential, so it also handles singular A. C and D
carry through unchanged. An absent D stays absent. Supply a finite positive
sample period in the model's time units and retain it alongside the returned
model, which does not store the period.

For example, the [MPC example](../examples/mpc/README.md) samples a double
integrator every 0.2 seconds. Holding acceleration a for one interval adds
0.2a to velocity and 0.02a to position in addition to the initial velocity's
contribution. Each solve plans 20 intervals. The next warm start shifts the
remaining 19 inputs forward and appends zero acceleration.

## Plant ports

[`PlantModel`](https://github.com/Akreon-LLC/akreon-control/blob/main/include/akreon/control/model/plant_model.hpp)
assigns roles to input columns and output rows at compile time. For a plant
with disturbances w, controls u, performance outputs z, and measurements y,
the roles determine which matrices enter a formulation.

| Role | Selected block | Use |
| --- | --- | --- |
| Exogenous input | B_w | How disturbances drive the state |
| Control input | B_u | How actuators drive the state |
| Performance output | C_z | What the design regulates |
| Measurement output | C_y | What the observer can measure |

Feedthrough blocks select both an input and an output role. Two ports can
have equal widths and still serve different purposes. Check the layout
against the physical channel order before assembling a problem.

## State feedback

For continuous [state feedback](https://github.com/Akreon-LLC/akreon-control/blob/main/include/akreon/control/feedback/state_feedback.hpp),
the convention is u = Kx. The closed-loop matrix is A + B_u K. Introducing
a positive-definite matrix P and the lifted variable Y = KP makes the product
(A + B_u K)P affine in the decision variables, giving AP + B_u Y.

![State feedback, H2 and H-infinity formulations, and their polytopic variants](images/feedback.svg)

The H₂ and H∞ formulations add performance constraints. In
[polytopic H₂ feedback](https://github.com/Akreon-LLC/akreon-control/blob/main/include/akreon/control/feedback/h2_polytopic_state_feedback.hpp),
each plant vertex contributes matrix inequalities to one problem. Shared
decision variables enforce a common gain across the vertices.

## State estimation

A continuous [Luenberger observer](https://github.com/Akreon-LLC/akreon-control/blob/main/include/akreon/control/estimation/luenberger_observer.hpp)
uses the measurement error to correct the state estimate. Its homogeneous
error dynamics have matrix A − LC_y. Left multiplication by Q and the
substitution W = QL give QA − WC_y.

![Observer formulations and shared gain recovery](images/estimation.svg)

The side of the multiplication determines how to recover the gain. For a
four-state plant with two actuators and one measurement, the two
[recovery helpers](https://github.com/Akreon-LLC/akreon-control/blob/main/include/akreon/control/feedback/gain_recovery.hpp)
produce different shapes.

| Design | Lift | Recovery | Gain shape |
| --- | --- | --- | --- |
| State feedback | Y = KP | K = YP⁻¹ | 2 × 4 |
| Observer | W = QL | L = Q⁻¹W | 4 × 1 |

## From a solve to a usable gain

1. Inspect the Convex termination status, numerical event, and residuals
   before extracting the lifted variables.
2. Check the gain recovery event separately. If symmetric inversion reports
   an event, the helpers return a zero matrix with that event.
3. Check the recovered dynamics on the intended plant and time domain.
   Continuous-time stability requires eigenvalues in the open left half-plane.
   Discrete-time stability requires magnitudes below one.

The optional [C and Python bindings](https://github.com/Akreon-LLC/akreon-control/blob/main/bindings/README.md)
adapt runtime arrays to compiled C++ dimensions. The [roadmap](ROADMAP.md)
distinguishes the public synthesis APIs from example-specific MPC, MHE, and
CLF-CBF-QP formulations.

## Refresh the diagrams offline

Run from the repository root with Python 3, C++26-capable Clang, Graphviz,
and sibling Linalg and Convex checkouts.

```sh
python3 docs/architecture.py
git diff -- docs/headers.svg docs/images/
```

Use `--linalg-include PATH` and `--convex-include PATH` for other include
directories. Clang traces each Control header independently. Graphviz renders
all views from the same traces. Update `GROUPS` for unclassified headers and
`FOCUS` for the detailed views. Local fonts and Graphviz versions can affect
layout.
