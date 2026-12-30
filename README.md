# Mean field theory is exact for lattice gauge theory in high dimensions

Paper: [mean-field-theory-for-lattice-gauge-theory.pdf](mean-field-theory-for-lattice-gauge-theory.pdf)

Yitzchak Shmalo

Wilson's lattice gauge theory in d dimensions with any compact group, at fixed c = (d-1) beta. The
normalised logarithm of the partition function does not increase with d and converges to the mean field
value, with an error of order d^(-1/5) in every volume. The same holds for the ground energy of the
Kogut-Susskind Hamiltonian. Mean field theory is also proved for higher form gauge fields, and for
interactions on linear hypergraphs of large degree.

Mean field theory and its expansion in 1/d for lattice gauge theory go back to Balian, Drouffe and Itzykson; the
review of Drouffe and Zuber predicts a first order transition for large d. References are in the paper.

- `main.tex`, `mean-field-theory-for-lattice-gauge-theory.pdf`: the paper; figures are in `fig/`.
- `code/check.py`: exact partition functions of Z_2 and Z_3 gauge theory on small boxes.
- `code/bounds.py`: the one-plaquette and mean field bounds.
- `code/check_forms.py`: the same check for spins and two-form fields.
- `code/figures.py`: writes `fig/` and prints the numbers quoted in the text.

To rebuild: run `python figures.py` in `code/`, then compile `main.tex`. Needs numpy.
