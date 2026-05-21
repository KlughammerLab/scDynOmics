#!/bin/bash

echo "Cleaning up build artifacts..."

# Remove the HTML folder
if [ -d "html" ]; then
    # Attempt to remove, and check if it succeeded
    if rm -rf "html"; then
        echo " -> Successfully removed html"
    else
        echo " -> Error: Failed to remove html"
    fi
fi

# Remove the doctrees folder
if [ -d "doctrees" ]; then
    # Attempt to remove, and check if it succeeded
    if rm -rf "doctrees"; then
        echo " -> Successfully removed doctrees"
    else
        echo " -> Error: Failed to remove doctrees"
    fi
fi

# Remove the generated folder
if [ -d "generated" ]; then
    # Attempt to remove, and check if it succeeded
    if rm -rf "generated"; then
        echo " -> Successfully removed generated"
    else
        echo " -> Error: Failed to remove generated"
    fi
fi

echo "Process finished!"
