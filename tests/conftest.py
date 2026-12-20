import os

# The protocol black-box suite starts real gateways and models; it only runs
# when asked for (scripts/test_blackbox.sh sets ECHOBRIDGE_BLACKBOX=1).
collect_ignore = [] if os.environ.get("ECHOBRIDGE_BLACKBOX") else ["blackbox"]
