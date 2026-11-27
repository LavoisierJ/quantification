"""

This script is used to extract all ksi values from the NJ files of the emulator simulations.
We use the json files associated to the root files, that contain all information about events that weren't detected by the array.

"""

import numpy as np
from glob import glob
import json
import sys


def is_unique(*lsts):
    """
    Check if the elements of the lists are unique.
    """
    arr = np.vstack(lsts)
    _, ind = np.unique(arr, axis=1, return_index=True)
    out = np.zeros(shape=arr.shape[1], dtype=bool)
    out[ind] = True
    return out

json_files_path = sorted(glob("/sps/grand/jlavoisier/output/data_treatment/pipeline_eff/quality_cuts/sims_emulator/json_files/*.json"))

E_array = np.array([])
zenith_array = np.array([])
azimuth_array = np.array([])
X_max_array = np.array([])
array_k_array = np.array([])

N_trial_array = np.array([])
S_sim_array = np.array([])

zenith_bins = np.sort([87.99995739, 82.83774538, 77.61621062, 72.2876517 , 66.79527228, 61.06630634, 54.99999485])
energy_bins = np.array([8, 8.2, 8.4, 8.6, 8.8, 9.0, 9.2, 9.4, 9.6])

N_trials = np.array([[800, 800, 600, 400, 800, 800],
                     [800, 800, 200, 200, 400, 800],
                     [800, 200, 200, 200, 400, 800],
                     [800, 200, 100, 200, 200, 800],
                     [800, 200, 100, 200, 400, 800],
                     [600, 200, 100, 200, 400, 600],
                     [400, 100, 100, 100, 400, 800],
                     [200, 200, 200, 200, 200, 600]
                     ])

S_array = np.array([[48, 48, 72, 100, 144, 900],
                    [48, 48, 72, 100, 256, 576],
                    [48, 48, 72, 182, 400, 900],
                    [64, 64, 90, 182, 576, 1600],
                    [64, 64, 90, 182, 1296, 1600],
                    [64, 64, 90, 182, 1296, 3600],
                    [64, 64, 110, 256, 1600, 8100],
                    [64, 64, 240, 420, 1296, 10000]
                    ])


for file in json_files_path:
    print(f"Processing file: {file.split('/')[-1]}")
    with open(file, 'r') as f:
        data = json.load(f)

        E = np.array([row["fixed"][3] for row in data])
        zenith_rad = np.array([row["fixed"][4] for row in data])*180/np.pi
        azimuth_rad = np.array([row["fixed"][5] for row in data])*180/np.pi
        X_max = np.array([row["fixed"][9] for row in data])
        array_k = np.array([row["fixed"][10] for row in data])

        mask_unique_ksi = is_unique(E, zenith_rad, azimuth_rad, X_max)

        E=np.clip(E[mask_unique_ksi], energy_bins[0], energy_bins[-1])
        zenith_rad=np.clip(zenith_rad[mask_unique_ksi], zenith_bins[0], zenith_bins[-1]-0.00001)
        azimuth_rad=azimuth_rad[mask_unique_ksi]
        X_max=X_max[mask_unique_ksi]
        array_k=array_k[mask_unique_ksi]

        try:
            N_tested_core = N_trials[np.digitize(E, energy_bins) - 1, np.digitize(zenith_rad, zenith_bins) - 1]
        except:
            print(f"Error in file: {file.split('/')[-1]}")
            print(f"zenith_rad: {np.sum(zenith_rad>= zenith_bins[-1])} {zenith_rad[zenith_rad>= zenith_bins[-1]]}")
            print(len(E_array), len(N_trial_array))
            sys.exit(1)
        S_sim = S_array[np.digitize(E, energy_bins) - 1, np.digitize(zenith_rad, zenith_bins) - 1]

        # save the values in the arrays
        E_array = np.concatenate([E_array, E])
        zenith_array = np.concatenate([zenith_array, zenith_rad])
        azimuth_array = np.concatenate([azimuth_array, azimuth_rad])
        X_max_array = np.concatenate([X_max_array, X_max])
        array_k_array = np.concatenate([array_k_array, array_k])
        N_trial_array = np.concatenate([N_trial_array, N_tested_core])
        S_sim_array = np.concatenate([S_sim_array, S_sim])

        print(f"Number of ksi values in the file: {len(E)}")


# Save the arrays in a npz file
np.savez("/sps/grand/jlavoisier/output/data_treatment/pipeline_eff/quality_cuts/simulations/emulator/analysis/ksi_values.npz",
         E_array=E_array,
         zenith_array=zenith_array,
         azimuth_array=azimuth_array,
         X_max_array=X_max_array,
         array_k_array=array_k_array,
         N_trial_array=N_trial_array,
         S_sim_array=S_sim_array
         )

