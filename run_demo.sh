#!/bin/sh
# Compile and run the demo with plain javac/java (JDK only).
# Usage: ./run_demo.sh                  synthetic-data demo
#        ./run_demo.sh examples/sample.csv
set -eu
cd "$(dirname "$0")"
mkdir -p out
javac -d out $(find src/main -name '*.java')
java -cp out neuron.tree.Main "$@"
