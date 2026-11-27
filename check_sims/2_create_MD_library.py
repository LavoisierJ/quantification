"""

This script creates a library of Monitoring Data traces to add to noiseless simulations.
Since the data batch we use is extracted from June to August 2026, we extract MD files from the same period.

For each NJ file of the emilator simulation, we create an MD library matching the number of triggered antenna in the NJ file. 
For example, if an NJ file has 10 events with 5 triggered antennas each, we will extract 50 MD traces from the MD files to create a library of traces.

"""

import sys
import os

import numpy as np
from glob import glob
import grand.dataio.data_handling as dh



def count_traces_in_file(nj_file):
    """
    Count the number of triggered antennas in a given NJ file.
    """
    nj_data = dh.DataFile(nj_file)
    n_ant_trig = 0

    # Get the number of events in the NJ file
    event_list = nj_data.tadc.get_list_of_events()

    for event_number, run_number in event_list:
        # Get the number of triggered antennas for this event
        nj_data.tadc.get_event(event_number, run_number)
        n_ant_trig += len(nj_data.tadc.du_id)

    nj_data.close()
    return n_ant_trig

def record_md_traces(n_ant_trig,
                     md_files,
                     nj_file
                     ):
    """
    Record MD traces to create a library of traces for a given NJ file.
    """

    # Number of MD fiels to open to cover all antennas triggered in the NJ file. 
    # Each MD file has 4014 antennas, so we need to open enough MD files to cover all triggered antennas in the NJ file.
    number_of_files_to_open = n_ant_trig // 4014 + 1

    # Draw randomly the MD files to open to cover all antennas triggered in the NJ file.
    md_files_to_open = np.random.choice(md_files, size=number_of_files_to_open, replace=False) # one md file cannot be drawn multiple times

    # Initialize the library of traces
    MD_traces = np.zeros((0, 3, 1024))

    # Loop through the MD files and extract the required number of traces
    for md_file in md_files_to_open:
        # Load the MD data
        md_data = dh.DataFile(str(md_file))

        md_adc = md_data.tadc

        n_event_i = md_adc.get_number_of_entries()

        for i in range(n_event_i):
            md_adc.get_entry(i)
            trace = np.array(md_adc.trace_ch[0][1:])

            if np.std(trace[0]) >= 20 or np.std(trace[1]) >= 20 or np.std(trace[2]) >= 20:
                continue  # Skip this trace if the standard deviation is too high

            # Check if the trace has the right shape (3, 1024)
            if trace.shape != (3, 1024):
                print(f"Trace shape is {trace.shape}, expected (3, 1024). Skipping this trace.")
                continue  # Skip this trace if it doesn't have the right shape

            # Append the trace to the library
            MD_traces = np.append(MD_traces, [trace], axis=0) # take the channels 1, 2, and 3 for each event

            if MD_traces.shape[0] == n_ant_trig:  # Check if we have enough traces of the current NJ file
                # Save the library of traces for the current NJ file
                md_file_name = nj_file.split("/")[-1].replace(".root", "")
                np.save(f"/sps/grand/jlavoisier/output/data_treatment/pipeline_eff/quality_cuts/sims_emulator/MD_library/MD_{md_file_name}.npy", 
                        MD_traces
                        )  # Save the library of traces to a .npy file

                print(f"Library of traces for NJ file {nj_file} saved.")

                print("Library of traces for NJ file {} saved.".format(nj_file))

                # Exit the loop once we have enough traces
                break

        if MD_traces.shape[0] == n_ant_trig:
            break

        md_data.close()


# ----------------------------------------------



if __name__ == "__main__":

    # Take as argument the NJ file to process
    if len(sys.argv) != 2:
        print("Usage: python 2_create_MD_library.py <NJ_file>")
        sys.exit(1)

    nj_file = sys.argv[1]

    # Check if the file exists
    check_file = nj_file.split("/")[-1].replace(".root", "")
    if os.path.exists(f"/sps/grand/jlavoisier/output/data_treatment/pipeline_eff/quality_cuts/sims_emulator/MD_library/MD_{check_file}.npy"):
        print(f"Library of traces for NJ file {nj_file} already exists. Exiting.")
        sys.exit(0)


    # Count the number of triggered antennas in the NJ file
    n_ant_trig = count_traces_in_file(nj_file)
    print(f"Number of triggered antennas in NJ file {nj_file}: {n_ant_trig}")

    # Extract all MD files from the specified period
    md_files = sorted(glob("/sps/grand/data/gp80/GrandRoot/2025/06/*MD*")) + sorted(glob("/sps/grand/data/gp80/GrandRoot/2025/07/*MD*")) + sorted(glob("/sps/grand/data/gp80/GrandRoot/2025/08/*MD*"))

    record_md_traces(n_ant_trig, 
                     md_files, 
                     nj_file)