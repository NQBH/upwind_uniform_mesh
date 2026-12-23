# Upwind transport • verification programs for R16

Companion to *The uniform mesh minimizes the worst L¹ error of monotone upwind mixtures* by Nguyen Quan Ba Hong. All lengths are measured in reference cell widths. The programs generate deterministic tests and reference outputs. No external data, network, solver or plotting library is needed. The MIT License covers these programs and the accompanying data. AI assistance included ChatGPT 6.3 Astra and Codex for proof development, coding and verification.

## Reproduction

Use Python 3.10 or later with assertions enabled. The reference run used CPython 3.12.16. From this directory run the following shell commands. On other systems run the Python commands individually and compare standard output with the corresponding TXT files.

~~~sh
sha256sum -c SHA256SUMS
set -e
for f in blocks comparisons descent mass numerics visc_check crosscheck
do
    python3 -B "$f.py" > "$f.rerun"
    cmp "$f.rerun" "$f.txt"
done
~~~

The source distribution includes no rerun files. The pseudorandom lists in blocks.py use seed 23312026. A different implementation of the random generator or rounding in floating point diagnostics may affect printed output. Investigate any mismatch independently of the assertions.

## What each program checks

| Program | Calculation |
|---|---|
| blocks.py | Propagates edge probabilities. Checks 4,056 blocks for 195 laws, with the equality condition and local stability estimates. |
| comparisons.py | Evolves cell averages and integrates both sides of the exact jump. Compares 12,610 blocks and 864 mesh–schedule pairs. Reproduces the negative signed sum, Euler ceiling bracket, order effect, table and varying-step examples. |
| descent.py | Tests all permitted move choices from its constructed states. Verifies the differentiated and finite reduction identities, padding, strict first move and classification. |
| mass.py | Tests log-concavity, nearest mass, mode height and the explicit Euler coefficient on 2,013 schedules counted with multiplicity. |
| numerics.py | Maximizes the shortfall on each quadratic branch by exact edge propagation. Reproduces the four travel-100 norms and two one-step order examples. |
| visc_check.py | Checks the unit half-step formulas exactly, then compares the complex phase calculation with the edge law at tolerance 1e-11. |
| crosscheck.py | Imports three of the above programs. Compares all six example norms as fractions and the tied-branch plateau values. |

## Scope

The first six scripts run independently. The last is an integration test. Counts across programs can overlap. Rational arithmetic or common integer denominators are used for the exact comparisons. Floating point is used for decimal printouts, Gaussian diagnostics and complex phase tests. The first travel-100 comparison uses the same schedule. The second gives each grid its own largest Euler step. The unit-grid value at Courant number one lies outside the strict comparison hypothesis.

The exhaustive part uses the alphabet 1/2, 3/4, 1, 3/2, 2, 3 restricted to widths at least the trial floor. At floor 1/2 the counts are the seven point masses at 1 through 7 and the equal mixtures on {0,7} and {1,7}. At floor 3/4 they are the point mass at 4 and the mixture on {0,5} with weights 1/3 and 2/3. The period tests consider every nonconstant mean-one word of lengths 2 through 6 on 1/2, 1, 3/2 with four Euler schedules. Only the three possible window types are needed for the symbolic negative-sum example. These finite checks leave the general theorems to the mathematical proofs.
