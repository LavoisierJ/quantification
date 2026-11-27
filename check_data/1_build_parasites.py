import time

import grand.dataio.data_handling as dh
import grand.analysis.fitting as fit
import grand.analysis.signals.extraction as ext
import grand.analysis.constants as cons

import numpy as np
import awkward as ak
import os
import sys
import warnings
from scipy.signal import hilbert
from scipy.optimize import differential_evolution
import psutil

import sqlite3
import argparse

from grand import ECEF, Geodetic, GRANDCS, LTP







# ---------------------- Constants ----------------------

c_light = 299792458.0 # in m/s, the speed of light in vacuum
c_air = c_light/1.0003 # in m/s, the speed of light in air at sea level
coord_DAQ = Geodetic(latitude=40.99434, longitude=93.94177, height=1262)
coord_origin = coord_DAQ
sigma_time_antennas = 5 # in ns, timing error of antennas
magnetic_field = np.array([26579.3, +34.0, - 50127.7])/np.linalg.norm(np.array([26579.3, +34.0, - 50127.7]))

antenna_path = '/pbs/home/j/jlavoisier/flaginator/flaginator/basics/list_antennas_GP80_xyz_origin_0_rtk.txt'



# nb_points_trace = 1024
# nb_points_trace = 512

def polarization(list_trace,
                 magnetic_field
                 ) :
    """
    Entries:
        trace : shape (3, 1024) trace of the antenna in voltage
        magnetic_field : shape (3,) magnetic field vector at the location of the antenna
    Output:
        polarization of one triggered antenna
    """

    voltage_norm = np.sqrt((list_trace[0])**2 + (list_trace[1])**2 + (list_trace[2])**2)

    volt_pulse = np.argwhere(voltage_norm > 3*np.mean(voltage_norm[nb_points_trace//2:]))
    voltpulse = np.full(nb_points_trace, False)
    if len(volt_pulse) != 0 :
        voltpulse[np.int32(volt_pulse[0][0]):np.int32(volt_pulse[-1][0])] = True
    
    V_vect = np.zeros(3)
    # print(np.sum(pulse))
    if np.sum(voltpulse) > 1 :
        for k in range(3) :
            V_vect[k] = np.max(list_trace[k][voltpulse]) - np.min(list_trace[k][voltpulse])
            e_vect = V_vect / np.sqrt(np.sum(V_vect**2)) # Unitary vector in the direction of V
            scalar_product = np.dot(magnetic_field, e_vect)
    else :
        scalar_product = 2

    return(np.abs(scalar_product))

# -------------------------------------------------------------

def causal_antennas(file_root,
                    entry_index,
                    list_antennas_xyz) :
    file_root.tadc.get_entry(entry_index)
    file_root.trawvoltage.get_entry(entry_index)

    time_seconds = np.array(file_root.tadc.du_seconds)
    time_nanoseconds = np.array(file_root.tadc.du_nanoseconds)

    du_id_events = file_root.tadc.du_id
    du_id_events_index = np.array([[i, du_id_events[i]] for i in range(len(du_id_events))])

    # Check for empty antennas, if there is, delete them from the time arrays and the du_id_events array
    if 0 in time_seconds :
        index_empty = np.where(time_seconds == 0)[0]
        time_seconds = np.delete(time_seconds, index_empty)
        time_nanoseconds = np.delete(time_nanoseconds, index_empty)
        du_id_events = np.delete(du_id_events, index_empty)
        du_id_events_index = np.delete(du_id_events_index, index_empty, axis=0)

    du_trigg, idx, dupp_du = np.unique(du_id_events, 
                                  return_index=True, 
                                  return_counts=True
                                  )
    du_trigg, dupp_du = du_trigg[np.argsort(idx)], dupp_du[np.argsort(idx)]

    if np.sum(dupp_du) == len(du_trigg) :
        return np.arange(len(du_trigg))
    du_id_dupp_trigg = du_trigg[dupp_du != 1]
    du_id_once_trigg = du_trigg[dupp_du == 1]

    # Time reference is the minimum time in the event
    time_seconds0 = time_seconds - np.min(time_seconds)
    time_nanoseconds0 = time_nanoseconds - time_nanoseconds[np.argmin(time_seconds)]
    time_trigger0 = time_seconds0 + time_nanoseconds0 / 1e9

    # Create an array to store the indices of causal antennas
    causal_du_indices = np.array([], dtype=int)

    # Appending to causal_du_indices the indices of antennas triggered only once
    for k in range(len(du_id_once_trigg)) :
        antenna_index = np.where(du_id_events == du_id_once_trigg[k])[0][0]
        causal_du_indices =  np.append(causal_du_indices, antenna_index)

    # Time stamps of antennas triggered only once
    time_stamp_du_once = time_trigger0[[np.where(du_id_events == du_id_once_trigg[j])[0][0] for j in range(len(du_id_once_trigg))]]

    # Loop over all DUs triggered multiple times
    for du_id in du_id_dupp_trigg :
        list_index = du_id_events_index[du_id_events_index[:,1] == du_id]
        list_times_i = time_trigger0[list_index[:,0]]
        time_diff_sum = np.zeros(len(list_times_i))
        mask_pair_antennas_causal = np.full(len(list_times_i), True, dtype=bool) # check if antennas are causal with each other (if they are not, they will be removed from the list of causal antennas)
        position_du_i = list_antennas_xyz[list_antennas_xyz[:,0] == du_id, 1:4][0]
        
        # Loop over all times this DU was triggered
        for i in range(len(list_times_i)) :
            # Loop over all DUs triggered once
            for j in range(len(time_stamp_du_once)) :
                position_du_j = list_antennas_xyz[list_antennas_xyz[:,0] == du_id_once_trigg[j], 1:4][0]
                dist_i_j = np.linalg.norm(position_du_i - position_du_j)
                # The causal antenna should minimize the sum of |t_i - t_j| - d_ij/c
                time_diff_j = np.abs(time_stamp_du_once[j] - list_times_i[i]) - (dist_i_j / c_air)
                mask_pair_antennas_causal[i] &= (time_diff_j < 0) # if time_diff_j is positive, the two antennas cannot be causal with each other
                time_diff_sum[i] += time_diff_j
                
        if not np.any(mask_pair_antennas_causal) : # if no antenna is causal with any of the antennas triggered once, we cannot determine which one is the causal antenna, so we skip this DU
            continue
        
        antenna_index_min = list_index[mask_pair_antennas_causal][np.argmin(time_diff_sum[mask_pair_antennas_causal]),0]
        causal_du_indices = np.append(causal_du_indices, antenna_index_min)
    
    return causal_du_indices

# ---------------------- Time of triggering in the trace -----------------------

def trigger_time_in_trace(list_trace
                          ):
    """
    Entry:
        list_trace : shape (3, 1024) trace of the antenna in adc
    Output:
        peaktime : time of the peak in the trace (in ns)
    """
    t = np.arange(0, nb_points_trace*2, 2)
    Emodulus = np.sqrt(list_trace[0]**2+list_trace[1]**2+list_trace[2]**2)
    hilbert_amp = np.abs(hilbert(Emodulus))
    peaktime = t[np.int32(np.argmax(hilbert_amp))]

    return(peaktime)

# -------------------------------------------------------

def treat_one_event(root_file_CD,
                    index,
                    list_antennas_xyz
                    ) :
    """
    Entries :
        root_file_CD : the root file being studied
        index : root index of the event studied
    Output :
        True if the event is to be flagged
        False otherwise
        along with info of event
    """
    nb_events = root_file_CD.tadc.get_entries()

    root_file_CD.trawvoltage.get_entry(index)
    root_file_CD.tadc.get_entry(index)
    
    list_ant_indices = causal_antennas(root_file_CD, 
                                        index,
                                        list_antennas_xyz
                                        )
    n_ant = len(list_ant_indices)

    if n_ant < 5 :
        print(f"Event {index} has only {n_ant} antennas triggered, skipping...")
        raise ValueError("Not enough antennas in the event")
    
    
    print("\n------------------ Event ", index, "/", nb_events-1, " ------------------")
    print("Number of antennas in the event: ", n_ant, root_file_CD.tadc.du_id)
    list_traces = np.zeros((n_ant, 3, nb_points_trace), dtype=np.int64)

    # list_antenna_positions = np.zeros((n_ant, 3), dtype=np.float32)
    list_antenna_pos_cartesian = np.zeros((n_ant, 3), dtype=np.float32)
    list_trigger_time_seconds = np.zeros(n_ant)
    list_trigger_time_nanoseconds = np.zeros(n_ant)
    list_du_id = np.zeros(n_ant)

    # Store the traces and the time of trigger of each antenna to use them later
    for i in range(n_ant) :
        # Trace storage in voltage
        try :
            for j in range(3) :
                list_traces[i][j] = root_file_CD.trawvoltage.trace_ch[int(list_ant_indices[i])][int(j+1)]
        except IndexError:
            print(f"Error occurred while accessing trace for antenna {i}")

        du_id = root_file_CD.tadc.du_id[int(list_ant_indices[i])]
        list_du_id = np.append(list_du_id, du_id)
            
        # Position of each antenna
        list_antenna_pos_cartesian[i] = list_antennas_xyz[list_antennas_xyz[:,0] == du_id][0,1:4]

        # list_antenna_positions[i][0] = root_file_CD.trawvoltage.gps_lat[int(list_ant_indices[i])]
        # list_antenna_positions[i][1] = root_file_CD.trawvoltage.gps_long[int(list_ant_indices[i])]
        # list_antenna_positions[i][2] = root_file_CD.trawvoltage.gps_alt[int(list_ant_indices[i])]

        # Time of triggering of antennas
        # For more precision, add the timing of highest amplitude
        peaktime = trigger_time_in_trace(list_traces[i])

        list_trigger_time_nanoseconds[i] = root_file_CD.tadc.du_nanoseconds[int(list_ant_indices[i])] + peaktime
        list_trigger_time_seconds[i] = root_file_CD.tadc.du_seconds[int(list_ant_indices[i])]

    argmin_time_trigger = np.argmin(list_trigger_time_seconds)
    ref_sec = np.min(list_trigger_time_seconds)
    ref_ns = list_trigger_time_nanoseconds[argmin_time_trigger]
    list_trigger_time_seconds = list_trigger_time_seconds - ref_sec
    list_trigger_time_nanoseconds = list_trigger_time_nanoseconds - ref_ns

    list_trigger_time = list_trigger_time_seconds + list_trigger_time_nanoseconds / 1e9


    timing = ref_sec


    polar_event = np.zeros(n_ant)
    
    for i in range(n_ant) :
        polar_event[i] = np.abs(polarization(list_traces[i], 
                                      np.array([26579.3, +34.0, - 50127.7])/np.linalg.norm(np.array([26579.3, +34.0, - 50127.7]))))

    med_polar = np.median(polar_event[polar_event < 2])

    
    # ---------------------------------------------------------
    # Beginning parameters measurement

    t_1 = time.time()
    theta, phi = fit.PWF_semianalytical(list_antenna_pos_cartesian, 
                                    list_trigger_time, 
                                    # sigma=5
                                    )
    chi2_pwf_reduced = fit.PWF_loss((theta, phi), 
                                    list_antenna_pos_cartesian, 
                                    list_trigger_time, 
                                    verbose=False, 
                                    c=cons.c_light, 
                                    n=cons.n_atm, 
                                    sigma=5e-9)/(len(list_trigger_time) - 2)
    t_2 = time.time()
    print("time for PWF reconstruction: ", t_2 - t_1, "s")
    print('Chi2 delay PWF calculated.', chi2_pwf_reduced)

    theta_swf_rad, phi_swf_rad, r_xmax, t_s = fit.recons_swf(theta, phi, 
                                                             list_trigger_time, 
                                                             list_antenna_pos_cartesian, 
                                                             sigma = 5e-9)
    Xsource = fit.compute_Xsource_cartesian_coords(theta_swf_rad, phi_swf_rad, r_xmax)


    chi2_swf_reduced = fit.SWF_loss(theta_swf_rad, 
                                    phi_swf_rad, 
                                    r_xmax, t_s, 
                                    list_antenna_pos_cartesian, 
                                    list_trigger_time, 
                                    sigma=5e-9)/(len(list_trigger_time) - 4)
    t_3 = time.time()
    print("time for SWF reconstruction: ", t_3 - t_2, "s")
    print('Chi2 delay SWF calculated.', chi2_swf_reduced)
    
    ADC_traces_list = []
    for v in list_traces:
        ADC_traces_list.append(ext.convert_voltage_to_ADC(v, channels=[0,1,2])) #now only the 3 channels are stored
    ADC_traces = np.array(ADC_traces_list)

    list_peak_amps = np.array([ext.get_peak_amplitude(ADC_traces[i], channels=[0,1,2])
                          for i in range(len(list_trigger_time))])
    theta_adf, phi_adf, delta_omega, scaling_factor = fit.recons_ADF(theta, phi, 
                                                                     list_peak_amps, 
                                                                     list_antenna_pos_cartesian, 
                                                                     Xsource[0]
                                                                     )
    best_params = theta_adf, phi_adf, delta_omega, scaling_factor
    chi2_adf_reduced = fit.ADF_loss(best_params, 
                                    list_peak_amps, 
                                    list_antenna_pos_cartesian, 
                                    Xsource[0])/(len(list_trigger_time) - 4)
    t_4 = time.time()
    print("time for ADF reconstruction: ", t_4 - t_3, "s")
    print('Chi2 delay ADF calculated.', chi2_adf_reduced)

    # ----
    t_PWF = t_2 - t_1
    t_SWF = t_3 - t_2
    t_ADF = t_4 - t_3

    # print('PWF reconstruction done.', theta*180/np.pi, phi*180/np.pi)
    # print('SWF reconstruction done.', Xsource[0])

    # ak.to_json(ak.Array([event]), f"{write_path}/event_{index}.json")

    return(timing, np.array([theta_adf, phi_adf]), med_polar, chi2_pwf_reduced, chi2_swf_reduced, chi2_adf_reduced, t_PWF, t_SWF, t_ADF)



if __name__ == "__main__":
    file = sys.argv[1]
    fname = file.split('/')[-1]

    if "512trace" in fname:
        nb_points_trace = 512
    else:
        nb_points_trace = 1024

    write_path = f'/sps/grand/jlavoisier/output/data_treatment/pipeline_eff/quality_cuts/selection_2/{fname}'
    os.makedirs(write_path, exist_ok=True)

    # if the output file already exists, exit to avoid overwriting
    if os.path.exists(f"{write_path}/chi2_list.npy"):
        print(f"File {write_path} was already treated. Exiting to avoid overwriting.")
        sys.exit(1)

    file_root = dh.DataFile(file)

    print('--------------------------------------------------------------------')
    print("Treating file: ", file)
    print('--------------------------------------------------------------------')

    list_antennas_xyz = np.loadtxt(antenna_path, dtype=np.float32)

    n_ant_list = np.array([])
    time_of_trigger = np.array([])
    polar_list = np.array([])
    chi2_PWF_list = np.array([])
    chi2_SWF_list = np.array([])
    chi2_ADF_list = np.array([])
    theta_list = np.array([])
    phi_list = np.array([])

    t_PWF_list = np.array([])
    t_SWF_list = np.array([])
    t_ADF_list = np.array([])

    nb_events = file_root.tadc.get_entries()

    for i in range(nb_events):
    # for i in range(5):
        try :
            n_ant, timing, direction, med_polar, chi2_PWF, chi2_SWF, chi2_ADF, t_PWF, t_SWF, t_ADF = treat_one_event(file_root, 
                                                                                                    i, 
                                                                                                    list_antennas_xyz
                                                                                                    )

            n_ant_list = np.append(n_ant_list, n_ant)
            chi2_PWF_list = np.append(chi2_PWF_list, chi2_PWF)
            chi2_SWF_list = np.append(chi2_SWF_list, chi2_SWF)
            chi2_ADF_list = np.append(chi2_ADF_list, chi2_ADF)
            theta_list = np.append(theta_list, direction[0])
            phi_list = np.append(phi_list, direction[1])
            polar_list = np.append(polar_list, med_polar)
            time_of_trigger = np.append(time_of_trigger, timing)



            t_PWF_list = np.append(t_PWF_list, t_PWF)
            t_SWF_list = np.append(t_SWF_list, t_SWF)
            t_ADF_list = np.append(t_ADF_list, t_ADF)
        except Exception as e:
            warnings.warn(f"Event {i} could not be treated: {e}")
            continue

    process = psutil.Process()
    print(process.memory_info().rss)
    print(f"Total time for PWF: {np.sum(t_PWF_list):.2f} s")
    print(f"Total time for SWF: {np.sum(t_SWF_list):.2f} s")
    print(f"Total time for ADF: {np.sum(t_ADF_list):.2f} s")

    np.save(f"{write_path}/chi2_list.npy", np.array([n_ant_list, 
                                                    time_of_trigger, 
                                                    theta_list, 
                                                    phi_list, 
                                                    polar_list, 
                                                    chi2_PWF_list, 
                                                    chi2_SWF_list, 
                                                    chi2_ADF_list
                                                    ]))
    np.save(f"{write_path}/time_list.npy", np.array([t_PWF_list, t_SWF_list, t_ADF_list]))