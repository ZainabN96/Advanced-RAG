# Data Science Lab GPU Server — User Guide

## Getting an Account
Students request an account on the lab server "dsl-gpu01" by filling form LAB-ACC-2 and getting it signed by their course instructor. Accounts are created within two working days. Each account has a home directory quota of 50 GB. Large datasets must be stored in the shared /scratch directory, which is cleaned automatically every 30 days.

## Connecting to the Server
Connect with SSH using the command ssh username@dsl-gpu01.university.edu.pk on port 2222. Access from outside campus requires the university VPN. After three failed password attempts the account is locked for 15 minutes by the fail2ban service.

## Running Jobs with SLURM
Jobs must be submitted through the SLURM scheduler and must not be run directly on the login node. Use sbatch job.sh to submit a batch job and squeue -u username to see your queued jobs. The command scancel followed by the job ID cancels a job. Each student may use at most 2 GPUs at a time, and the maximum wall time of a single job is 24 hours. Interactive sessions can be started with srun --gres=gpu:1 --pty bash.

## Common Error Codes
Error E-4012 means the GPU quota has been exceeded; wait for one of your running jobs to finish or cancel it. Error E-5003 means the job exceeded its memory limit and was killed by the out-of-memory handler; request more memory with the --mem option. Error E-2210 indicates that the conda environment could not be found, which usually happens when the environment was created on the login node with a different path. Error E-7781 means the disk quota of the home directory is full; move data to /scratch.

## Python Environments
Use Miniconda to create isolated environments, for example conda create -n rag python=3.11. Do not install packages system-wide with sudo, as students do not have root access. PyTorch with CUDA 12.1 is preinstalled in the shared environment named torch-cuda121.

## Support
For problems with the server, open a ticket on the lab helpdesk portal or email the lab engineer. Tickets marked as urgent are answered within four hours during working days.
