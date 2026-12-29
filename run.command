#!/bin/bash

# Move to the directory where this script is located
cd "$(dirname "$0")"

# Activate the virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Run the main Python script using python3
echo "Running KeirinTracker..."
python3 main.py

# Pause to see the output or errors before the terminal window closes
echo ""
echo "Press any key to close..."
read -n 1
