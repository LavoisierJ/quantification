"""

This script creates AN simulation files (i.e. moiseless simulations with added experimental noise).
We use the emulator simulaitons and create TTrees with AN data on which we program the event reconstruction.

"""

import os
import sys

import numpy as np
from glob import glob
import grand.dataio.data_handling as dh

import grand.dataio.data_tree as dt
import grand.dataio.run_trees as rt
import grand.dataio.event_trees as et

import ROOT

def copy_TTree(input_file,
               MD_file,
               output_file
               ) :
    """
    This function copies the TTree from the input file to the output file.
    It is used to create a new TTree with the same structure as the input file, but with added noise.

    Parameters
    ----------
    input_file : str
        Path to the input file containing the original TTree.
    MD_file : str
        Path to the Monitoring Data file containing the noise traces to be added.
    output_file : str
        Path to the output file where the new TTree will be saved.

    Returns
    -------
    None
    """
    
    # Open the input file and get the TTree
    input_root = dh.DataFile(input_file)
    
    # Create a new output file and copy the TTree structure
    output_root = ROOT.TFile(output_file, "RECREATE")

    tshower = et.TShower(_file=output_root) # create trees related to the same file
    tadc = et.TADC(_file=output_root)
    tshowersim = et.TShowerSim(_file=output_root)
    
    # Copy each entry from the input TTree to the output TTree
    event_list = input_root.tadc.get_list_of_events()

    # Load the MD traces from the specified file
    md_traces = np.load(MD_file)  # shape (n_antennas, 3, 1024)
    index = 0  # Initialize index to keep track of the current MD trace

    for event_number, run_number in event_list:
        input_root.tadc.get_event(event_number, run_number)
        input_root.tshower.get_event(event_number, run_number)
        input_root.tshowersim.get_event(event_number, run_number)

        # Fill the output TTree with the current entry
        tshower.run_number = run_number
        tshower.event_number = event_number
        tshower.energy_primary = input_root.tshower.energy_primary
        tshower.energy_em = input_root.tshower.energy_em
        tshower.zenith = input_root.tshower.zenith
        tshower.azimuth = input_root.tshower.azimuth
        tshower.shower_core_pos = input_root.tshower.shower_core_pos
        tshower.xmax_pos = input_root.tshower.xmax_pos
        tshower.primary_type = input_root.tshower.primary_type
        tshower.xmax_grams = input_root.tshower.xmax_grams

        tshowersim.run_number = run_number
        tshowersim.event_number = event_number
        tshowersim.tested_core_positions = input_root.tshowersim.tested_core_positions

        tadc.run_number = run_number
        tadc.event_number = event_number
        tadc.du_id = input_root.tadc.du_id
        tadc.du_count = input_root.tadc.du_count
        tadc.du_seconds = input_root.tadc.du_seconds

        # Add time jitter to time arrival at each antenna: μ = 0, σ = 5 ns
        time_arrival = input_root.tadc.du_nanoseconds
        jitter = np.random.normal(loc=0, scale=5, size=len(time_arrival))
        tadc.du_nanoseconds = time_arrival + jitter

        # Add the MD traces to the TADC tree
        nj_traces = input_root.tadc.trace_ch
        n_ant = np.shape(np.array(nj_traces))[0]
        tadc.trace_ch = nj_traces + md_traces[index:index+n_ant]  # Add the MD traces to the NJ traces
        index += n_ant  # Update the index for the next event

        tshower.fill()
        tadc.fill()
        tshowersim.fill()

    tshower.write(output_file)
    tadc.write(output_file)
    tshowersim.write(output_file)


if __name__ == "__main__":

    # Either we launch the script to convert all files at once (might be demanding) = 0
    # Or we launch the script to convert a single file (using argv) = 1
    method = 1

    if method == 0:
        # Extract all NJ files from the emulator simulations
        nj_files = sorted(glob("/sps/grand/jlavoisier/output/data_treatment/pipeline_eff/quality_cuts/sims_emulator/NJ/*"))

        # Load the MD traces library
        MD_traces = sorted(glob("/sps/grand/jlavoisier/output/data_treatment/pipeline_eff/quality_cuts/sims_emulator/MD_library/*"))

        # Loop through the NJ files and create AN simulation files
        for nj_file in nj_files:
            print(f"Processing NJ file: {nj_file}")

            # Create the output file name for the AN simulation
            output_file = nj_file.replace("NJ", "AN")

            md_file_name = nj_file.split("/")[-1].replace(".root", "")
            md_file = f"/sps/grand/jlavoisier/output/data_treatment/pipeline_eff/quality_cuts/sims_emulator/MD_library/MD_{md_file_name}.npy"

            if not os.path.exists(md_file):
                print(f"MD file not found: {md_file}")
                continue

            # Copy the TTree from the NJ file to the AN file, adding noise from the MD traces
            copy_TTree(nj_file, md_file, output_file)

            print(f"AN simulation file created: {output_file}")

    elif method == 1:

        # Get the input NJ file from command line arguments
        if len(sys.argv) != 2:
            print("Usage: python 3_create_AN_sims.py <input_NJ_file>")
            sys.exit(1)

        input_nj_file = sys.argv[1]
        print(f"Processing NJ file: {input_nj_file}")

        # Create the output file name for the AN simulation
        output_file = input_nj_file.replace("NJ", "AN")

        # Get the corresponding MD file
        md_file_name = input_nj_file.split("/")[-1].replace(".root", "")
        md_file = f"/sps/grand/jlavoisier/output/data_treatment/pipeline_eff/quality_cuts/sims_emulator/MD_library/MD_{md_file_name}.npy"

        if not os.path.exists(md_file):
            print(f"MD file not found: {md_file}")
            sys.exit(1)

        # if the output file already exists, exit to avoid overwriting
        if os.path.exists(output_file):
            print(f"AN simulation file already exists: {output_file}")
            sys.exit(1)

        # Copy the TTree from the NJ file to the AN file, adding noise from the MD traces
        copy_TTree(input_nj_file, md_file, output_file)

        print(f"AN simulation file created: {output_file}")