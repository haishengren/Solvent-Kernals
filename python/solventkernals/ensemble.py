"""Reduce matched PCM or RISM conformer energies after the independent solves."""

from dataclasses import dataclass
from math import exp, fsum, isfinite, log
from operator import index

_KB = 1.380649e-23 / 1.602176634e-19  # exact SI definitions, eV/K


@dataclass(frozen=True)
class EnsembleSolvation:
    energy: float  # solution minus gas free energy, eV
    populations: tuple[float, ...]  # normalized solution probabilities, input order


def _partition(log_weights):
    largest = max(log_weights)
    if not isfinite(largest):
        raise ValueError("Nonfinite partition sum; check energy and temperature units")
    terms = [exp(x - largest) for x in log_weights]
    total = fsum(terms)
    return largest + log(total), tuple(x / total for x in terms)


class ConformerEnsemble:
    """One gas reference for repeated solvent calculations.

    Supply gas free energies per conformer in eV, at a common temperature.
    Degeneracies count equivalent states not already included in these energies.
    evaluate() takes solution-minus-gas shifts in eV, not solution totals.
    """

    def __init__(self, gas_ev, *, temperature_kelvin=298.15, degeneracies=None):
        g = tuple(map(float, gas_ev))
        if not g or not all(map(isfinite, g)):
            raise ValueError("Expected nonempty finite gas energies in eV")
        self._kt = _KB * float(temperature_kelvin)
        if not isfinite(self._kt) or self._kt <= 0:
            raise ValueError("Expected a positive finite temperature in kelvin")
        counts = (
            (1,) * len(g) if degeneracies is None else tuple(map(index, degeneracies))
        )
        if len(counts) != len(g) or min(counts) < 1:
            raise ValueError("Expected one positive degeneracy per conformer")
        origin = min(g)
        self._logs = tuple(log(n) - (a - origin) / self._kt for a, n in zip(g, counts))
        self._gas, self._pop = _partition(self._logs)

    @property
    def gas_populations(self):
        return self._pop

    def evaluate(self, shifts_ev):
        """Return ensemble solvation free energy and solution probabilities."""
        shifts = tuple(map(float, shifts_ev))
        if len(shifts) != len(self._logs) or not all(map(isfinite, shifts)):
            raise ValueError("Expected one finite shift in eV per gas conformer")
        # Keep log weights: a state with numerically zero gas probability
        # may be important in solution. Center the shifts independently.
        origin = min(shifts)
        solution, pop = _partition(
            [x - (d - origin) / self._kt for x, d in zip(self._logs, shifts)]
        )
        return EnsembleSolvation(origin - self._kt * (solution - self._gas), pop)
