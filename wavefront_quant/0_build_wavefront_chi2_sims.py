"""

Measure the chi2 associated to the PWF, SWF and ADF models of simulated events, and save them in a numpy array for later use.
If you haven't processed any event of the simulation, start here. If you only want the PWF or SWF results, see in wavefront/PWF_quant or wavefront/SWF_quant respectively for the corresponding scripts.

"""

import grand.dataio.data_handling as dh
import grand.analysis.fitting as fit
import grand.analysis.signals.extraction as ext
import grand.analysis.constants as cons

import numpy as np
import sys
from glob import glob
from scipy.signal import hilbert



def pass_threshold(list_traces,
                   threshold=60,
                   ):
    """
    Inputs
        list_traces: list of list, containing the traces of the 3 channels for an antenna (X,Y,Z), shape(3,1024)
        threshold: threshold for the peak value of the signal
    Output
        Boolean indicating whether the signal passes the threshold (tested over channels X and Y)
    """
    # indicator = False

    # trace = np.sqrt(list_traces[0]**2 + list_traces[1]**2) # EW component of the signal
    # if np.max(np.abs(trace)) > threshold:
    #     indicator = True

    traces = np.asarray(list_traces)

    traces_xy = traces[:2, :]

    # Enveloppes de Hilbert : forme (2, n_samples)
    envelopes_xy = np.abs(hilbert(traces_xy, axis=-1))

    envelope_x = envelopes_xy[0]
    envelope_y = envelopes_xy[1]

    envelope_xy = np.sqrt((envelope_x**2 + envelope_y**2) / 2.0)
    max_xy = np.max(envelope_xy, axis=-1)

    indicator = max_xy > threshold
    return(indicator)


def select_GP65_antennas(tree_adc,
                         event_id,
                         correspondance,
                         ) :
    """
    Entries:
        tree_adc: the adc tree cintaining the list of du_id
        event_id: index of event to look through
        corresponce: 2d-array with correspondance between GP65 antennas and Coreas simulated antennas
    Output:
        list of indexes corresponding to GP65 antennas
    """
    tree_adc.get_entry(event_id)
    list_du_id = tree_adc.du_id

    list_valid_indexes = np.array([])
    for i in range(len(list_du_id)):
        if np.isin(list_du_id[i], correspondance[0]):
            list_valid_indexes = np.append(list_valid_indexes, i)
    
    return(list_valid_indexes)


def get_wavefront_chi2(AN_file,
                       NJ_file,
                       shower_file,
                       array_dus
                       ) :
    """
    Entries:
        AN_file: list of paths to the AN files (simulated events)
        NJ_file: list of paths to the NJ files (simulated events)
        shower_file: list of paths to the shower files (simulated events)
        array_dus: 2d-array with correspondance between GP65 antennas and Coreas simulated antennas
    Output:
        theta_ADF: list of reconstructed zenith angles (ADF)
        phi_ADF: list of reconstructed azimuth angles (ADF)
        chi2_pwf: list of reduced chi2 values for the PWF model
        chi2_swf: list of reduced chi2 values for the SWF model
        chi2_adf: list of reduced chi2 values for the ADF model
        n_ant_trig: list of number of triggered antennas for each event
        theta_PWF: list of reconstructed zenith angles (PWF)
        phi_PWF: list of reconstructed azimuth angles (PWF)
        theta_SWF: list of reconstructed zenith angles (SWF)
        phi_SWF: list of reconstructed azimuth angles (SWF)
        theta_true: list of true zenith angles (from simulation)
        phi_true: list of true azimuth angles (from simulation)
    """

    chi2_pwf = np.array([])
    chi2_swf = np.array([])
    chi2_adf = np.array([])
    n_ant_trig = np.array([])

    theta_PWF = np.array([])
    phi_PWF = np.array([])
    theta_SWF = np.array([])
    phi_SWF = np.array([])
    theta_ADF = np.array([])
    phi_ADF = np.array([])

    theta_true = np.array([])
    phi_true = np.array([])

    t = np.arange(0, 1024*2, 2)

    for i in range(len(AN_file)):
        run_path = glob(AN_file[i].split("/adc_")[0] + "/run_*_L1_0000.root")[0]

        print("AN file : ", AN_file[i])
        print("NJ file : ", NJ_file[i])
        print("Run file : ", run_path)

        file_sims = dh.DataFile(AN_file[i])
        file_NJ = dh.DataFile(NJ_file[i])
        file_run = dh.DataFile(run_path)
        file_shower = dh.DataFile(shower_file[i])
        
        adc = file_sims.tadc
        adc_NJ = file_NJ.tadc
        run = file_run.trun
        shower = file_shower.tshower
        run.get_run(1)
        n_event_i = adc.get_number_of_entries()

        # if not the same number of events in AN, NJ and shower files, raise an error
        n_event_NJ = adc_NJ.get_number_of_entries()
        if n_event_i != n_event_NJ:
            print(f"Number of events in AN file ({n_event_i}) and NJ file ({n_event_NJ}) do not match.")
            continue


        print("Number of events in this file : ", n_event_i)

        for j in range(n_event_i) :
            # print("Event ", j+1, " / ", n_event_i)

            adc.get_entry(j)
            adc_NJ.get_entry(j)
            shower.get_entry(j)
            # print("Theta : ", shower.zenith, " -- Phi : ", shower.azimuth)

            GP65_indexes = select_GP65_antennas(adc, j, array_dus)
            # measure the EW component of the voltage for this event, for each antenna that detected it, and save it for the maximum SNR value among all antennas
            n_ant_i = len(GP65_indexes)
            list_traces = np.zeros((n_ant_i,3,1024))
            list_traces_NJ = np.zeros((n_ant_i,3,1024))

            valid_ant = np.array([], dtype=int) # list of antennas that were triggered (passed T1)

            time_nanoseconds = np.array([])
            time_seconds = np.array([])

            for k in range(n_ant_i) :
                list_traces[k,0] = adc.trace_ch[int(GP65_indexes[k])][0]
                list_traces[k,1] = adc.trace_ch[int(GP65_indexes[k])][1]
                list_traces[k,2] = adc.trace_ch[int(GP65_indexes[k])][2]

                list_traces_NJ[k,0] = adc_NJ.trace_ch[int(GP65_indexes[k])][0]
                list_traces_NJ[k,1] = adc_NJ.trace_ch[int(GP65_indexes[k])][1]
                list_traces_NJ[k,2] = adc_NJ.trace_ch[int(GP65_indexes[k])][2]

                du_id = adc.du_id[int(GP65_indexes[k])]

                # if pass_T1(list_traces[k], du_id, correspondance=array_dus) :
                if pass_threshold(list_traces_NJ[k], 
                                threshold=60
                                ) :
                    valid_ant = np.append(valid_ant, int(GP65_indexes[k]))
                    Emodulus = np.sqrt(list_traces[k,0]**2+list_traces[k,1]**2+list_traces[k,2]**2)
                    hilbert_amp = np.abs(hilbert(Emodulus))
                    peak_time = t[np.int32(np.argmax(hilbert_amp))]
                    time_seconds = np.append(time_seconds, adc.du_seconds[int(GP65_indexes[k])])
                    time_nanoseconds = np.append(time_nanoseconds, adc.du_nanoseconds[int(GP65_indexes[k])] + peak_time)
            
            if len(valid_ant) < 5 : # We want to have at least 5 ant that were triggered
                continue
            
            theta_true = np.append(theta_true, shower.zenith)
            phi_true = np.append(phi_true, shower.azimuth)

            print("Event ", j+1, " / ", n_event_i, " -- Number of triggered antennas : ", len(valid_ant))

            time_nanoseconds = time_nanoseconds - time_nanoseconds[np.argmin(time_seconds)]
            time_seconds = time_seconds - time_seconds.min() # we set the minimum time to 0 for better precision in the next steps
            time_ant = time_seconds + time_nanoseconds*1e-9
            du_id = np.asarray(adc.du_id)[valid_ant]
            # print("Triggered antennas DU id : ", du_id)


            du_indices = np.asarray(adc.get_dus_indices_in_run(run))[valid_ant]
            x_ants = np.asarray(run.du_xyz)[du_indices]


            theta_pwf, phi_pwf = fit.PWF_semianalytical(x_ants, time_ant)
            chi2_pwf_reduced = fit.PWF_loss((theta_pwf, phi_pwf), 
                                            x_ants, 
                                            time_ant, 
                                            c=cons.c_light, 
                                            n=cons.n_atm, 
                                            sigma=5e-9)/(len(valid_ant) - 2)
            
            theta_PWF = np.append(theta_PWF, theta_pwf)
            phi_PWF = np.append(phi_PWF, phi_pwf)

            theta_swf_rad, phi_swf_rad, r_xmax, t_s = fit.recons_swf(theta_pwf, 
                                                                    phi_pwf, 
                                                                    time_ant, 
                                                                    x_ants, 
                                                                    sigma = 5e-9
                                                                    )
            chi2_swf_reduced = fit.SWF_loss(theta_swf_rad, 
                                                    phi_swf_rad, 
                                                    r_xmax, 
                                                    t_s, 
                                                    x_ants, 
                                                    time_ant, 
                                                    sigma=5e-9)/(len(valid_ant) - 4)
            
            Xsource = fit.compute_Xsource_cartesian_coords(theta_swf_rad, 
                                                        phi_swf_rad, 
                                                        r_xmax
                                                        )
            theta_SWF = np.append(theta_SWF, theta_swf_rad)
            phi_SWF = np.append(phi_SWF, phi_swf_rad)

            ADC_traces_list = []
            for v in list_traces:
                ADC_traces_list.append(ext.convert_voltage_to_ADC(v, channels=[0,1,2])) #now only the 3 channels are stored
            ADC_traces = np.array(ADC_traces_list)

            list_peak_amps = np.array([ext.get_peak_amplitude(ADC_traces[i], channels=[0,1,2])
                                for i in range(len(time_ant))])
            theta_adf, phi_adf, delta_omega, scaling_factor = fit.recons_ADF(theta_swf_rad, phi_swf_rad, 
                                                                            list_peak_amps, 
                                                                            x_ants, 
                                                                            Xsource[0]
                                                                            )
            best_params = theta_adf, phi_adf, delta_omega, scaling_factor
            chi2_adf_reduced = fit.ADF_loss(best_params, 
                                            list_peak_amps, 
                                            x_ants, 
                                            Xsource[0])/(len(time_ant) - 4)

            theta_ADF = np.append(theta_ADF, 
                                theta_adf
                                )
            phi_ADF = np.append(phi_ADF, 
                                phi_adf
                                )
            chi2_pwf = np.append(chi2_pwf, 
                                chi2_pwf_reduced
                                )
            chi2_swf = np.append(chi2_swf, 
                                chi2_swf_reduced
                                )
            chi2_adf = np.append(chi2_adf, 
                            chi2_adf_reduced
                            )
            n_ant_trig = np.append(n_ant_trig, 
                                len(valid_ant)
                                )

        return(theta_ADF, phi_ADF, 
                chi2_pwf, 
                chi2_swf, 
                chi2_adf, 
                n_ant_trig, 
                theta_PWF, phi_PWF, 
                theta_SWF, phi_SWF, 
                theta_true, phi_true
                )


if __name__ == "__main__":
    # Use: python script.py /path/to/AN_files /path/to/NJ_files

    AN_file = sorted(glob(f"{sys.argv[1]}/adc_*_L1_0000.root"))
    NJ_file = sorted(glob(f"{sys.argv[2]}/adc_*_L1_0000.root"))
    shower_file = sorted(glob(f"{sys.argv[2]}/shower_*.root"))

    array_dus = np.int32(np.loadtxt("/sps/grand/jlavoisier/code/quantification/check_sims/gp65_correspondance_ID_febID.txt").T) # so that it starts at 0 (ie use it for simulations)
    array_dus[0] = array_dus[0] - 65000 - 1

    theta_list, phi_list, chi2_pwf, chi2_swf, chi2_adf, n_ant_trig, theta_PWF, phi_PWF, theta_SWF, phi_SWF, theta_true, phi_true = get_wavefront_chi2(AN_file,
                                                                                                                                                      NJ_file,
                                                                                                                                                      shower_file,
                                                                                                                                                      array_dus
                                                                                                                                                      )



    print("Number of events processed : ", len(chi2_adf))
    print(f"Saving to: /sps/grand/jlavoisier/output/data_treatment/pipeline_eff/quality_cuts/simulations/COREAS/ADF_quant/{AN_file[0].split('/')[-2].split('-')[-1]}_chi2_n_ant.npy")


    np.save(f"/sps/grand/jlavoisier/output/data_treatment/pipeline_eff/quality_cuts/simulations/COREAS/ADF_quant/{AN_file[0].split('/')[-2].split('-')[-1]}_chi2_n_ant.npy", 
            np.array([n_ant_trig, chi2_adf, theta_list, phi_list, theta_true, phi_true])
            )
    np.save(f"/sps/grand/jlavoisier/output/data_treatment/pipeline_eff/quality_cuts/simulations/COREAS/ADF_quant/{AN_file[0].split('/')[-2].split('-')[-1]}_theta_phi.npy", 
            np.array([theta_PWF, phi_PWF, theta_SWF, phi_SWF, theta_list, phi_list, theta_true, phi_true])
            )


    np.save(f"/sps/grand/jlavoisier/output/data_treatment/pipeline_eff/quality_cuts/simulations/COREAS/SWF_quant/{AN_file[0].split('/')[-2].split('-')[-1]}_chi2_SWF_n_ant.npy", 
            np.array([n_ant_trig, chi2_swf, theta_list, phi_list, theta_true, phi_true])
            )
    np.save(f"/sps/grand/jlavoisier/output/data_treatment/pipeline_eff/quality_cuts/simulations/COREAS/PWF_quant/{AN_file[0].split('/')[-2].split('-')[-1]}_chi2_PWF_n_ant.npy", 
            np.array([n_ant_trig, chi2_pwf, theta_list, phi_list, theta_true, phi_true])
            )