#!/bin/bash
#SBATCH -D /home/yzy21/yy/cidp/10x_xenium_train/dt
#SBATCH --account TEICHMANN-SL3-CPU
#SBATCH -p icelake-himem
#SBATCH --nodes 1
#SBATCH --ntasks 10
#SBATCH --time 05:30:00

. /etc/profile.d/modules.sh

module purge
module load rhel8/default-icl

source /home/yzy21/.bashrc

date

# Output Files
wget https://s3-us-west-2.amazonaws.com/10x.files/samples/xenium/4.0.0/Xenium_V1_Human_Kidney_FFPE_Protein_updated/Xenium_V1_Human_Kidney_FFPE_Protein_updated_outs.zip
wget https://cf.10xgenomics.com/samples/xenium/4.0.0/Xenium_V1_Human_Kidney_FFPE_Protein_updated/Xenium_V1_Human_Kidney_FFPE_Protein_updated_xe_outs.zip


# Supplemental Files
wget https://cf.10xgenomics.com/samples/xenium/4.0.0/Xenium_V1_Human_Kidney_FFPE_Protein_updated/Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image.ome.tif
wget https://cf.10xgenomics.com/samples/xenium/4.0.0/Xenium_V1_Human_Kidney_FFPE_Protein_updated/Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_imagealignment.csv
wget https://cf.10xgenomics.com/samples/xenium/4.0.0/Xenium_V1_Human_Kidney_FFPE_Protein_updated/Xenium_V1_Human_Kidney_FFPE_Protein_updated_annotation.geojson

date

echo complete!!!