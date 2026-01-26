# For loop calling looking_for_my_hat.py with different loop id
# Just locally as an sh file
#!/bin/bash

for i in {0..74}
do
   python looking_for_my_hat.py --slurm-id $i
done
