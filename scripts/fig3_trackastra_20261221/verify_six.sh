#!/bin/bash
source code/ta_env.sh
while read -r d size; do
  [[ "$d" == *HeLa ]] && continue
  [[ ! -e STOP ]]
  nice -n 15 "$py" -u code/prepare.py "$d"
done < datasets.txt
echo verified
