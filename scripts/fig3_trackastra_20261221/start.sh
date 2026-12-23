#!/bin/bash
source code/ta_env.sh
uptime
nice -n 15 "$py" -u code/dispatch_pilot.py
