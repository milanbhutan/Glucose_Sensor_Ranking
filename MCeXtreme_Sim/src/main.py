from hardware_model.multi_chan import multi_channel_analysis
import numpy as np
import photon_sim.sim_metrics as metrics
from photon_sim.sim_gen import generate_simulations

generate_simulations("refractive_index")
generate_simulations("convergence")
generate_simulations("sensor")