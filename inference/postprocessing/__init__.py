from .color_correction import WaveletColorCorrector
from .degrid import NAFNet, NAFNetDeGrid

__all__ = ["NAFNet", "NAFNetDeGrid", "PhaseLockedDeGrid", "WaveletColorCorrector"]


def __getattr__(name):
    if name == "PhaseLockedDeGrid":
        from .phase_degrid import PhaseLockedDeGrid

        return PhaseLockedDeGrid
    raise AttributeError(name)
