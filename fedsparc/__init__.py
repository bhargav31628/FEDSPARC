"""FedSPARC: federated domain adaptation with shared ETF geometry, quantized class packets and farm-side EM."""
__version__ = "0.2.0"
N_THR = 50          # fewer active labs -> per-lab trust (HPDA mode); N_THR or more -> grouped trust (group mode)
DEFAULT_BITS = 4.0  # average bits per packet component
