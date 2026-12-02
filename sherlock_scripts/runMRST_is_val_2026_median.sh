#!/bin/bash
#SBATCH --job-name=is_val_2026_median
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=serc
#SBATCH --time=00:20:00
#SBATCH --mem-per-cpu=8gb
#SBATCH -o /oak/stanford/groups/jcaers/sofiams/mrst_ccs/struct_phi_case_1/output_cluster/is_val_2026_median/error_output_Run_%A_%a.out
#SBATCH -e /oak/stanford/groups/jcaers/sofiams/mrst_ccs/struct_phi_case_1/output_cluster/is_val_2026_median/error_output_Run_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=sofiams@stanford.edu
#SBATCH --array=1-50
pwd; hostname; date
case_name="is_val_2026_median"
run=$SLURM_ARRAY_TASK_ID
echo This is SLURM task $SLURM_ARRAY_TASK_ID, running simulation $run of $case_name
cd /home/users/sofiams/code-dev/CCS_structure/Functions/
module load matlab
matlab -nodisplay -nodesktop -r "try, runC02simcluster_v4_2025('$case_name', '$run'); catch ME, disp(getReport(ME, 'extended', 'hyperlinks', 'off')), exit(1), end, exit(0);"
date
