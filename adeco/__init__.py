"""ADECO-CRN reference implementation.

Sub-packages
------------
data       RadioML loading (safe unpickling), synthetic PU-signal generator, H0/H1 construction
detectors  energy detector, ADTL (LSTM) detector, CNN baseline, training / transfer utilities
optim      benchmark functions, AVOA, PSO, GWO, hybrid AVOA-PSO, binary feature selection
fusion     hard-decision fusion rules, trust-weighted Byzantine-resilient fusion, DNN fusion
sim        slot-level cognitive-radio network simulator (PU activity, channel, energy, MAC)
rl         tabular Q-learning and DQN agents
"""
__version__ = "1.0.0"
