"""PySCF adapter for a caller-initialized SolventKernals runtime."""
from libsolvent.pyscf_pcm import PCM as _ReferencePCM, _patch_pcm_class
from . import ParallelBackend, evaluate


class PCM(_ReferencePCM):
    """PySCF PCM interface; solve each request on the active Kokkos backend."""
    _backend = ParallelBackend.Kokkos
    _solve = staticmethod(evaluate)


LibSolventPCM = PCM


def pcm_for_scf(mol):
    return PCM(mol)


def patch_pyscf_pcm():
    """Install the local Kokkos-backed adapter explicitly; return previous hooks."""
    return _patch_pcm_class(PCM)


__all__ = ["LibSolventPCM", "PCM", "pcm_for_scf", "patch_pyscf_pcm"]
