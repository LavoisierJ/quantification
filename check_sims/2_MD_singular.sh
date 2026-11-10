#!/bin/bash -l

# SLURM options:

#SBATCH --job-name=MD_library         # Nom du job
#SBATCH --output=/sps/grand/jlavoisier/output/data_treatment/pipeline_eff/quality_cuts/sims_emulator/MD_library/out/%j_create_MD_library.log   # Standard output et error log

#SBATCH --partition=htc               # Choix de partition (htc par défaut)

#SBATCH --ntasks=1                    # Exécuter une seule tâche
#SBATCH --mem=8000                    # Mémoire en MB par défaut
#SBATCH --time=1-00:00:00             # Délai max = 7 jours

#SBATCH --mail-user=lavoisie@iap.fr   # Où envoyer l'e-mail
#SBATCH --mail-type=END,FAIL          # Événements déclencheurs (NONE, BEGIN, END, FAIL, ALL)

#SBATCH --licenses=sps                # Déclaration des ressources de stockage et/ou logicielles

# Commandes à soumettre :


conda activate grandlib_test

python /sps/grand/jlavoisier/code/quantification/check_sims/2_create_MD_library.py /sps/grand/jlavoisier/output/data_treatment/pipeline_eff/quality_cuts/sims_emulator/NJ/TTrees_from_parameters_0000_8.8-9.0_61-67.root