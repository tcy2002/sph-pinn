#!/usr/bin/env bash

python -m data.get_neighbors --folder ./data/wcsph/ --h 0.04 --max-neighbors 64
if [ $? -ne 0 ]; then
	echo "Failed to generate neighbor files."
	exit 1
fi

python -m data.get_neighbors --folder ./data/wcsph1/ --h 0.04 --max-neighbors 64
if [ $? -ne 0 ]; then
	echo "Failed to generate neighbor files."
	exit 1
fi

python -m data.get_neighbors --folder ./data/wcsph2/ --h 0.04 --max-neighbors 64
if [ $? -ne 0 ]; then
	echo "Failed to generate neighbor files."
	exit 1
fi

echo "All neighbor files generated successfully."
exit 0
